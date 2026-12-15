"""학습 데이터 일괄 생성: uv run python -m datagen.batch [--config batch.yaml] [--name v1] [--workers 4] [--dry-run]

config/batch.yaml의 개체 × 고장 시나리오 × 반복 횟수만큼 실행을 만들어 여러 코어로 나눠 돌린다.
결과는 data/batches/<이름>/ 에 모인다.
  runs/run0001.sqlite      측정값 (수집기 DB와 같은 형식). 파일 이름에 정답을 넣지 않는다
  labels/run0001_cooler.*  정답 라벨 CSV와 실행 조건 JSON
  manifest.csv             실행 목록과 정답 (개체, 시나리오, 학습/시험 구분, 시드, 끝난 이유)
  sources.json             만들 때 쓴 설정 전체. 이어서 할 때 설정이 바뀌지 않았는지 확인한다
중간에 멈춰도 다시 실행하면 끝난 실행은 건너뛰고 이어서 한다.
manifest.csv와 labels/는 채점·학습용이며 예지보전 시스템의 입력으로 쓰면 안 된다.
"""

import argparse
import csv
import json
import logging
import multiprocessing
import os
import time
import zlib
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from common.config import ROOT, load_yaml
from datagen.generate import EndRule, RunResult, RunSpec, generate, paths
from simulator.machine import load_configs

log = logging.getLogger("datagen")

BATCH_DIR = ROOT / "data" / "batches"
BYTES_PER_ROW = 100  # 측정 DB 한 행의 대략적인 크기 (실측 약 96 B)
RESULT_FIELDS = ["status", "end_reason", "sim_h", "rows", "wall_s"]
MANIFEST_FIELDS = [f.name for f in fields(RunSpec)] + RESULT_FIELDS + ["database", "labels"]


def run_seed(base: int, unit: int, scenario: str, repeat: int) -> int:
    """실행별 시드. 개체·시나리오·반복이 같으면 같고, 다른 항목을 더하거나 빼도 바뀌지 않는다."""
    seq = np.random.SeedSequence([base, unit, zlib.crc32(scenario.encode()), repeat])
    return int(seq.generate_state(1)[0])


def plan(cfg: dict, scenarios: dict) -> list[RunSpec]:
    """설정에서 실행 목록을 만든다. 순서와 run_id는 설정이 같으면 항상 같다."""
    unknown = [s for s in cfg["scenarios"] if s not in scenarios]
    if unknown:
        raise ValueError(f"config/faults.yaml에 없는 시나리오: {', '.join(unknown)}")
    seen: dict[int, str] = {}
    runs = []
    for split, (first, last) in cfg["units"].items():
        if not 0 <= first <= last:
            raise ValueError(f"units.{split}: [처음, 끝]이고 0 이상이어야 함")
        for unit in range(first, last + 1):
            if unit in seen:
                raise ValueError(f"개체 {unit}이(가) {seen[unit]}과 {split}에 모두 있음")
            seen[unit] = split
            for scenario in cfg["scenarios"]:
                for repeat in range(cfg["repeats"]):
                    runs.append((split, unit, scenario, repeat))
    return [
        RunSpec(f"run{i:04d}", split, unit, scenario, repeat, run_seed(cfg["seed"], unit, scenario, repeat))
        for i, (split, unit, scenario, repeat) in enumerate(runs, 1)
    ]


def load_sources() -> dict:
    """기계 설정과 레지스터 맵. 일괄 생성 전체가 이 한 벌을 쓴다."""
    return load_configs() | {"register_map": load_yaml("register_map.yaml")}


def _normalized(data: dict) -> dict:
    return json.loads(json.dumps(data, ensure_ascii=False))


def prepare(batch_dir: Path, cfg: dict, sources: dict) -> None:
    """처음이면 설정을 남기고, 이어서 하는 경우면 설정이 같은지 확인한다."""
    saved = batch_dir / "sources.json"
    current = _normalized({"batch": {k: v for k, v in cfg.items() if k != "workers"}} | sources)
    if saved.exists():
        if json.loads(saved.read_text(encoding="utf-8")) != current:
            raise SystemExit(
                f"{batch_dir}는 다른 설정으로 만들던 데이터입니다. 설정을 되돌리거나 다른 --name을 쓰세요."
            )
        return
    batch_dir.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {row["run_id"]: row for row in csv.DictReader(f)}


def write_manifest(path: Path, runs: list[RunSpec], results: dict[str, dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, MANIFEST_FIELDS)
        writer.writeheader()
        for spec in runs:
            done = results.get(spec.run_id)
            row = asdict(spec) | (done or {"status": "pending"})
            if done:
                row["database"] = f"runs/{spec.run_id}.sqlite"
                row["labels"] = f"labels/{spec.run_id}_{spec.scenario}.csv"
            writer.writerow(row)
    tmp.replace(path)  # 쓰는 도중에 멈춰도 이전 목록이 남게


def _result_row(r: RunResult) -> dict:
    return {
        "status": "done", "end_reason": r.end_reason, "sim_h": f"{r.sim_h:.3f}",
        "rows": r.rows, "wall_s": f"{r.wall_s:.1f}",
    }


def _work(args: tuple) -> RunResult:
    return generate(*args)


def run_batch(cfg: dict, batch_dir: Path, workers: int, sources: dict | None = None) -> list[RunResult]:
    """끝나지 않은 실행을 모두 만든다. 이번에 만든 실행의 결과를 돌려준다."""
    sources = sources or load_sources()
    runs = plan(cfg, sources["faults"]["scenarios"])
    prepare(batch_dir, cfg, sources)
    manifest = batch_dir / "manifest.csv"
    old = read_manifest(manifest)
    # 완성 파일과 목록 기록이 모두 있어야 끝난 실행이다. 하나만 있으면 다시 만든다.
    results = {
        s.run_id: {k: old[s.run_id][k] for k in RESULT_FIELDS}
        for s in runs
        if s.run_id in old and old[s.run_id]["status"] == "done" and paths(batch_dir, s.run_id)[0].exists()
    }
    pending = [s for s in runs if s.run_id not in results]
    write_manifest(manifest, runs, results)
    log.info("%s: 전체 %d회, 끝난 실행 %d회, 이번에 %d회", batch_dir.name, len(runs), len(results), len(pending))
    if not pending:
        return []

    end = EndRule(**cfg["end"])
    jobs = [(s, end, batch_dir, cfg["start_date"], cfg["sample_s"], sources) for s in pending]
    workers = max(1, min(workers, len(pending)))
    made: list[RunResult] = []
    t0 = time.perf_counter()

    def record(r: RunResult) -> None:
        made.append(r)
        results[r.run_id] = _result_row(r)
        write_manifest(manifest, runs, results)
        left = len(pending) - len(made)
        eta = (time.perf_counter() - t0) / len(made) * left
        log.info(
            "[%d/%d] %s %.1f h (%s), %.0f초 | 남은 시간 약 %.0f분",
            len(made), len(pending), r.run_id, r.sim_h, r.end_reason, r.wall_s, eta / 60,
        )

    if workers == 1:  # 시험·디버깅용. 같은 프로세스에서 차례로
        for job in jobs:
            record(_work(job))
    else:
        # spawn: Windows와 같은 방식으로 띄워 어느 PC에서나 같게 동작한다
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for r in pool.imap_unordered(_work, jobs):
                record(r)
    log.info("완료: %d회, %.1f분", len(made), (time.perf_counter() - t0) / 60)
    return made


def describe(cfg: dict, batch_dir: Path, sources: dict) -> None:
    """--dry-run: 실행 목록 요약과 디스크 사용량 상한."""
    runs = plan(cfg, sources["faults"]["scenarios"])
    old = read_manifest(batch_dir / "manifest.csv")
    pending = [s for s in runs if old.get(s.run_id, {}).get("status") != "done"]
    end = EndRule(**cfg["end"])
    print(f"결과 폴더: {batch_dir}")
    for split in cfg["units"]:
        units = sorted({s.unit for s in runs if s.split == split})
        print(f"  {split}: 개체 {units[0]}~{units[-1]} ({len(units)}대)")
    print(f"  시나리오 {len(cfg['scenarios'])}개 × 반복 {cfg['repeats']}회 → 전체 {len(runs)}회, 남은 {len(pending)}회")
    hours = sum(
        min(end.normal_h, end.max_h) if not sources["faults"]["scenarios"][s.scenario] else end.max_h
        for s in pending
    )
    size = hours * 3600 / cfg["sample_s"] * BYTES_PER_ROW
    print(f"  남은 실행의 시뮬레이션 시간 최대 {hours:,.0f} h, 디스크 최대 약 {size / 1e9:.1f} GB")
    print("  (고장 시나리오는 대개 max_h 전에 끝나므로 실제로는 이보다 적다)")


def main() -> None:
    parser = argparse.ArgumentParser(description="학습 데이터 일괄 생성 (Modbus 없이 직접 쓰기)")
    parser.add_argument("--config", default="batch.yaml", help="config/ 안의 설정 파일 (기본 batch.yaml)")
    parser.add_argument("--name", help="결과 폴더 이름 data/batches/<name>. 생략하면 설정의 name")
    parser.add_argument("--workers", type=int, help="동시에 돌릴 실행 수. 생략하면 설정값, 없으면 CPU 코어 수")
    parser.add_argument("--dry-run", action="store_true", help="실행 목록과 디스크 사용량만 보여 준다")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.name:
        cfg["name"] = args.name
    workers = args.workers or cfg.get("workers") or os.cpu_count() or 1
    if workers < 1:
        parser.error("--workers는 1 이상이어야 합니다")
    if cfg["sample_s"] < 1 or int(cfg["sample_s"]) != cfg["sample_s"]:
        parser.error("sample_s는 1 이상의 정수여야 합니다")
    batch_dir = BATCH_DIR / cfg["name"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.dry_run:
        describe(cfg, batch_dir, load_sources())
        return
    try:
        run_batch(cfg, batch_dir, workers)
    except KeyboardInterrupt:
        log.info("중단. 다시 실행하면 끝난 실행은 건너뛰고 이어서 합니다.")


if __name__ == "__main__":
    main()
