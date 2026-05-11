# evaluation/main_generation.py
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = (
    "/workspace/s/ddn/gemini/gemini-sharedata/space/wqmu4k88unnm/"
    "Models/Qwen/Qwen2.5-7B-Instruct"
)
DEFAULT_DATA_SOURCE = "math-ai/aime24"
DEFAULT_RAY_TMPDIR = "/raytmp/ray"


def str2bool(x: str) -> bool:
    if isinstance(x, bool):
        return x
    x = x.lower()
    if x in {"true", "1", "yes", "y"}:
        return True
    if x in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {x}")


def run(
    cmd: List[str],
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
    cwd: Optional[Path] = None,
    log_path: Optional[Path] = None,
) -> subprocess.CompletedProcess:
    cmd = [str(x) for x in cmd]
    cwd = cwd or PROJECT_ROOT
    env = env or os.environ.copy()

    print("\n[run]", " ".join(cmd), flush=True)

    if log_path is None:
        return subprocess.run(cmd, cwd=str(cwd), env=env, check=check)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n\n[run] " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()

        ret = proc.wait()
        if check and ret != 0:
            raise subprocess.CalledProcessError(ret, cmd)

        return subprocess.CompletedProcess(cmd, ret)


def build_env(args: argparse.Namespace) -> Dict[str, str]:
    env = os.environ.copy()

    # GPU 保持 8 张可见；不在 wrapper 里降 GPU。
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    # Ray / 线程控制。
    env["RAY_TMPDIR"] = args.ray_tmpdir
    env["RAY_ADDRESS"] = args.ray_address
    env["RAY_DISABLE_DOCKER_CPU_WARNING"] = "1"
    env["RAY_DEDUP_LOGS"] = "0"
    env["RAY_USE_MULTIPROCESSING_CPU_COUNT"] = "1"

    # 防止 torch / numpy / tokenizer / BLAS 在每个 worker 内部开很多线程。
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["MKL_NUM_THREADS"] = str(args.omp_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.omp_threads)
    env["NUMEXPR_NUM_THREADS"] = str(args.omp_threads)
    env["TOKENIZERS_PARALLELISM"] = "false"

    return env


def cleanup_ray(args: argparse.Namespace, env: Dict[str, str]) -> None:
    if not args.clean_ray:
        return

    run(["ray", "stop", "--force"], env=env, check=False)



def start_ray(args: argparse.Namespace, env: Dict[str, str], log_dir: Path) -> None:
    if not args.start_ray:
        return

    Path(args.ray_tmpdir).mkdir(parents=True, exist_ok=True)

    run(
        [
            "ray",
            "start",
            "--head",
            f"--port={args.ray_port}",
            f"--num-cpus={args.ray_num_cpus}",
            f"--num-gpus={args.ray_num_gpus}",
            f"--temp-dir={args.ray_tmpdir}",
            f"--object-store-memory={args.object_store_memory}",
            "--disable-usage-stats",
            "--include-dashboard=false",
        ],
        env=env,
        log_path=log_dir / "ray_start.log",
    )

    run(["ray", "status"], env=env, check=False, log_path=log_dir / "ray_status.log")


def prepare_data(args: argparse.Namespace, env: Dict[str, str], log_dir: Path) -> Path:
    run(
        [
            sys.executable,
            "-m",
            "alphaapollo.data_preprocess.prepare_rl_validation_data",
            "--data_source",
            args.data_source,
            "--splits",
            "test",
            "--local_dir",
            "./data",
        ],
        env=env,
        log_path=log_dir / "prepare_data.log",
    )

    test_path = PROJECT_ROOT / "data" / args.data_source / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Prepared test parquet not found: {test_path}")

    if not args.sanity:
        return test_path

    # sanity 模式只取前 N 条，避免 debug 时误跑完整 AIME24。
    import pandas as pd

    sanity_path = test_path.with_name(f"test_{args.sanity_num_questions}.parquet")
    df = pd.read_parquet(test_path)
    if len(df) == 0:
        raise RuntimeError(f"Empty dataset: {test_path}")

    df.head(args.sanity_num_questions).to_parquet(sanity_path, index=False)
    print(f"[data] sanity parquet saved: {sanity_path} shape={df.head(args.sanity_num_questions).shape}")
    return sanity_path


def run_generation(
    args: argparse.Namespace,
    env: Dict[str, str],
    data_path: Path,
    out_dir: Path,
    log_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = "sanity" if args.sanity else f"{args.num_samples}"
    output_json = out_dir / f"aime24_qwen25_7b_{suffix}.json"

    cmd = [
        sys.executable,
        "-m",
        "alphaapollo.core.generation.verl.trainer.main_generation",

        "trainer.nnodes=1",
        f"trainer.n_gpus_per_node={args.trainer_gpus_per_node}",

        f"data.path={data_path}",
        "data.prompt_key=prompt",
        f"data.n_samples={args.sanity_num_samples if args.sanity else args.num_samples}",
        f"data.batch_size={args.batch_size}",
        "data.return_raw_chat=True",
        "data.truncation=right",
        f"data.output_path={output_json}",
        "data.save2json=false",

        f"model.path={args.model_path}",

        f"rollout.temperature={args.temperature}",
        f"rollout.top_k={args.top_k}",
        f"rollout.top_p={args.top_p}",
        f"rollout.prompt_length={args.prompt_length}",
        f"rollout.response_length={args.sanity_response_length if args.sanity else args.response_length}",
        f"rollout.tensor_model_parallel_size={args.tensor_model_parallel_size}",
        f"rollout.gpu_memory_utilization={args.gpu_memory_utilization}",
        f"rollout.max_num_batched_tokens={args.max_num_batched_tokens}",
        "rollout.free_cache_engine=false",
        "rollout.name=vllm",

        "env.env_name=informal_math_training",
        f"env.seed={args.seed}",
        f"env.max_steps={args.sanity_max_steps if args.sanity else args.max_steps}",
        f"env.history_length={args.history_length}",
        f"env.resources_per_worker.num_cpus={args.env_worker_cpus}",

        "env.informal_math.memory_type=simple",
        f"env.informal_math.log_requests={str(args.log_requests).lower()}",
        f"env.informal_math.python_code_timeout={args.python_code_timeout}",
        f"env.informal_math.enable_python_code={str(args.enable_python_code).lower()}",
        f"env.informal_math.enable_local_rag={str(args.enable_local_rag).lower()}",
    ]

    print(f"[output] json:    {output_json}")

    run(cmd, env=env, log_path=log_dir / "generation.log")

    if not output_json.exists():
        raise RuntimeError("Generation finished but no output file was created.")

    metadata = {
        "model_path": args.model_path,
        "data_path": str(data_path),
        "seed": args.seed,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "num_samples": args.sanity_num_samples if args.sanity else args.num_samples,
        "batch_size": args.batch_size,
        "max_steps": args.sanity_max_steps if args.sanity else args.max_steps,
        "response_length": args.sanity_response_length if args.sanity else args.response_length,
        "prompt_length": args.prompt_length,
        "enable_python_code": args.enable_python_code,
        "enable_local_rag": args.enable_local_rag,
        "ray_num_cpus": args.ray_num_cpus,
        "ray_num_gpus": args.ray_num_gpus,
        "env_worker_cpus": args.env_worker_cpus,
        "output_json": str(output_json),
    }
    with (out_dir / f"generation_meta_{suffix}.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # 路径与模式
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-source", default=DEFAULT_DATA_SOURCE)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "q1"))
    parser.add_argument("--log-dir", default=str(PROJECT_ROOT / "logs" / "q1"))
    parser.add_argument("--sanity", action="store_true", help="Run a tiny 1-row sanity generation.")
    parser.add_argument("--sanity-num-questions", type=int, default=1)
    parser.add_argument("--sanity-num-samples", type=int, default=1)
    parser.add_argument("--sanity-response-length", type=int, default=256)
    parser.add_argument("--sanity-max-steps", type=int, default=1)

    # Ray
    parser.add_argument("--ray-tmpdir", default=DEFAULT_RAY_TMPDIR)
    parser.add_argument("--ray-address", default="auto")
    parser.add_argument("--ray-port", type=int, default=6379)
    parser.add_argument("--ray-num-cpus", type=int, default=80)
    parser.add_argument("--ray-num-gpus", type=int, default=8)
    parser.add_argument("--object-store-memory", type=int, default=2 * 1024 * 1024 * 1024)
    parser.add_argument("--start-ray", type=str2bool, default=True)
    parser.add_argument("--clean-ray", type=str2bool, default=True)

    # 线程
    parser.add_argument("--cuda-visible-devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--omp-threads", type=int, default=1)

    # generation
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--trainer-gpus-per-node", type=int, default=8)
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)

    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--prompt-length", type=int, default=2048)
    parser.add_argument("--response-length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)

    # env
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--history-length", type=int, default=1)
    parser.add_argument("--env-worker-cpus", type=float, default=1.0)
    parser.add_argument("--python-code-timeout", type=int, default=30)
    parser.add_argument("--enable-python-code", type=str2bool, default=True)
    parser.add_argument("--enable-local-rag", type=str2bool, default=False)
    parser.add_argument("--log-requests", type=str2bool, default=False)

    # 结束时是否停 Ray。debug 时建议 false，方便看日志；正式脚本可以 true。
    parser.add_argument("--stop-ray-after-run", type=str2bool, default=False)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("ray") is None:
        raise RuntimeError("ray command not found. Please activate the correct .venv first.")

    env = build_env(args)

    print("[project_root]", PROJECT_ROOT)
    print("[python]", sys.executable)
    print("[out_dir]", out_dir)
    print("[log_dir]", log_dir)
    print("[ray_tmpdir]", args.ray_tmpdir)
    print("[ray_address]", args.ray_address)

    try:
        cleanup_ray(args, env)
        start_ray(args, env, log_dir)
        data_path = prepare_data(args, env, log_dir)
        run_generation(args, env, data_path, out_dir, log_dir)
        print("[done] generation finished")
    finally:
        if args.stop_ray_after_run:
            run(["ray", "stop", "--force"], env=env, check=False)


if __name__ == "__main__":
    main()