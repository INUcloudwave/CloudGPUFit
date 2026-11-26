"use client";

import { useEffect, useRef, useState } from "react";
import type { GpuMemoryRequirement, JobResponse, PredictPayload, SloInput, XMemResult } from "@/lib/types";
import { errorMessageFor } from "@/lib/jobErrors";
import { WORKLOAD_SCHEMAS } from "@/lib/workloadSchema";
import RecommendationView from "@/components/RecommendationView";
import { describeLatency, describeWorkload } from "@/lib/sloPresets";

const POLL_INTERVAL_MS = 2000;

interface Props {
  jobId: string;
  onReset: () => void;
}

const FAMILY_ORDER = ["g4dn", "g5", "g6", "g6e", "g7", "g7e"];

function mib(bytes: number | null | undefined): string {
  if (bytes == null) return "-";
  return `${Math.round(bytes / 1024 ** 2).toLocaleString()} MiB`;
}

/** Per-GPU VRAM from vram_final/predict.py: reserved (allocator replay) +
 * outside (GPU-type constant). gpu_oom = does not fit that GPU. */
function GpuVramTable({ vram }: { vram: XMemResult }) {
  const rows = Object.values(vram.gpu_requirements || {})
    .filter((r): r is GpuMemoryRequirement => Boolean(r && r.aws_family))
    .sort((a, b) => FAMILY_ORDER.indexOf(a.aws_family!) - FAMILY_ORDER.indexOf(b.aws_family!));
  if (rows.length === 0) return null;
  return (
    <div className="rounded-lg border border-neutral-200 p-4 text-sm dark:border-neutral-700">
      <p className="mb-2 font-medium text-neutral-800 dark:text-neutral-200">GPU별 예측 VRAM</p>
      <table className="w-full text-left">
        <thead className="text-xs text-neutral-500">
          <tr>
            <th className="py-1 font-normal">인스턴스</th>
            <th className="py-1 font-normal">GPU</th>
            <th className="py-1 text-right font-normal">PyTorch 할당자</th>
            <th className="py-1 text-right font-normal">할당자 밖</th>
            <th className="py-1 text-right font-normal">예측 VRAM</th>
          </tr>
        </thead>
        <tbody className="font-mono text-xs">
          {rows.map((r) => (
            <tr key={r.gpu} className="border-t border-neutral-100 dark:border-neutral-800">
              <td className="py-1.5">{r.aws_family}</td>
              <td className="py-1.5 font-sans">{r.gpu.replace("NVIDIA ", "").replace(" Blackwell Server Edition", "")}</td>
              <td className="py-1.5 text-right">{r.status === "ok" ? mib(r.reserved_bytes) : "-"}</td>
              <td className="py-1.5 text-right">{mib(r.outside_estimate_bytes)}</td>
              <td className="py-1.5 text-right font-semibold">
                {r.status === "ok" ? (
                  mib(r.required_vram_bytes)
                ) : (
                  <span className="font-sans text-red-600 dark:text-red-400">메모리 부족</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-neutral-500">
        CPU에서 모델을 1회 실행해 메모리 요청을 기록하고, GPU별 PyTorch 할당자 동작을 시뮬레이션한 값입니다 (FP16, 단일 요청).
      </p>
    </div>
  );
}

function ConditionsSummary({ payload, slo }: { payload: PredictPayload; slo: SloInput | null }) {
  const schema = WORKLOAD_SCHEMAS[payload.type];
  const paramEntries = schema.fields
    .filter((f) => f.key !== "batch_size")
    .map((f) => [f.label, payload.params[f.key]] as const)
    .filter(([, value]) => value !== null && value !== undefined);

  return (
    <div className="rounded-lg border border-neutral-200 p-4 text-sm dark:border-neutral-700">
      <div className="mb-2 flex flex-wrap items-baseline gap-2">
        <span className="font-mono font-medium text-neutral-800 dark:text-neutral-200">{payload.model}</span>
        <span className="rounded-full bg-neutral-900 px-2 py-0.5 text-xs font-medium text-white dark:bg-white dark:text-neutral-900">
          {schema.label}
        </span>
      </div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-neutral-600 dark:text-neutral-400 sm:grid-cols-3">
        <div>
          <dt className="inline text-neutral-400">dtype: </dt>
          <dd className="inline font-mono">{payload.dtype}</dd>
        </div>
        <div>
          <dt className="inline text-neutral-400">최대 배치: </dt>
          <dd className="inline font-mono">{payload.batch_size}</dd>
        </div>
        {paramEntries.map(([label, value]) => (
          <div key={label}>
            <dt className="inline text-neutral-400">{label}: </dt>
            <dd className="inline font-mono">{String(value)}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-2 border-t border-neutral-100 pt-2 text-neutral-500 dark:border-neutral-800">
        리전: {payload.deployment.aws_region} · 예산: ${payload.deployment.budget_usd_per_hour.toFixed(4)}/시간
      </p>
      {slo && (
        <p className="mt-1 text-neutral-500">
          SLO: {describeLatency(slo, payload)} · {describeWorkload(slo)}
        </p>
      )}
    </div>
  );
}

/** Explains why there are 0 (or partial) runtime predictions — a normal
 * filter/adapter outcome (§10/§17), not necessarily an error to alarm over. */
function RuntimeStatusNote({ status, message }: { status: string; message?: string }) {
  const text: Record<string, string> = {
    no_candidates:
      "조건(VRAM/리전/예산)을 만족하는 AWS 인스턴스 후보가 없습니다. 인스턴스 가격 데이터가 아직 등록되지 않았을 수 있습니다.",
    no_installed_targets: "후보 인스턴스에 대해 설치된 eager_runtime 프로파일이 없습니다.",
    // The backend's skip reason is a developer-facing log line, not an error
    // the user can act on -- only the generic sentence is shown.
    skipped: "이 요청 조합은 현재 Runtime 예측 대상이 아닙니다.",
    error: message ?? "Runtime 예측 중 오류가 발생했습니다.",
  };
  const body = text[status];
  if (!body) return null;
  return (
    <p className="rounded-lg bg-amber-50 px-4 py-3 text-sm text-amber-700 dark:bg-amber-950 dark:text-amber-400">
      {body}
    </p>
  );
}

export default function JobFlow({ jobId, onReset }: Props) {
  const [job, setJob] = useState<JobResponse | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);
  // Distinct from fetchError: a 404 means this job_id is gone for good (e.g.
  // jobs.db was reset) -- retrying forever can't fix that, so polling stops
  // and the UI offers a way out instead of spinning silently.
  const [notFound, setNotFound] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [showRanking, setShowRanking] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    async function poll() {
      try {
        const res = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
        const data = (await res.json()) as JobResponse;
        if (cancelled) return;

        if (res.status === 404) {
          setNotFound(true);
          return;
        }

        if (!res.ok) {
          setFetchError("작업 상태를 불러오지 못했습니다.");
          timer = setTimeout(poll, POLL_INTERVAL_MS);
          return;
        }

        setFetchError(null);
        setJob(data);
        if (data.status === "queued" || data.status === "running") {
          timer = setTimeout(poll, POLL_INTERVAL_MS);
        }
      } catch {
        if (!cancelled) {
          setFetchError("작업 상태를 불러오지 못했습니다.");
          timer = setTimeout(poll, POLL_INTERVAL_MS);
        }
      }
    }

    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [jobId]);

  const runningSince = useRef<number | null>(null);
  useEffect(() => {
    if (job?.status !== "running") {
      runningSince.current = null;
      return;
    }
    if (runningSince.current === null) runningSince.current = Date.now();
    const id = setInterval(() => {
      setElapsed(Math.floor((Date.now() - (runningSince.current ?? Date.now())) / 1000));
    }, 1000);
    return () => clearInterval(id);
  }, [job?.status]);

  if (!job) {
    if (notFound) {
      return (
        <div className="mx-auto w-full max-w-xl space-y-4 text-center">
          <p className="text-sm text-neutral-500">
            이 작업을 찾을 수 없습니다. 삭제되었거나 만료된 job_id입니다.
          </p>
          <button
            type="button"
            onClick={onReset}
            className="rounded-lg bg-neutral-900 px-5 py-2.5 text-sm font-medium text-white dark:bg-white dark:text-neutral-900"
          >
            새 예측 시작
          </button>
        </div>
      );
    }
    return (
      <div className="mx-auto w-full max-w-xl text-center text-sm text-neutral-500">
        {fetchError ?? "작업 정보를 불러오는 중…"}
      </div>
    );
  }

  if (job.status === "queued" || job.status === "running") {
    return (
      <div className="mx-auto w-full max-w-xl space-y-4">
        <ConditionsSummary payload={job.payload} slo={job.slo} />
        <div className="space-y-4 text-center">
          <div className="mx-auto h-8 w-8 animate-spin rounded-full border-2 border-neutral-300 border-t-neutral-800 dark:border-neutral-700 dark:border-t-white" />
          <p className="text-sm text-neutral-700 dark:text-neutral-300">
            {job.status === "queued" ? "대기 중… (앞선 작업 완료를 기다리는 중)" : job.progress ?? "CPU 프로파일링 실행 중…"}
          </p>
          {job.status === "running" && <p className="text-xs text-neutral-500">{elapsed}초 경과</p>}
          <p className="text-xs text-neutral-500">
            네트워크가 아니라 모델 크기·배치 크기·시퀀스 길이에 비례해 CPU 연산 시간이 늘어납니다 — 큰 모델은 수십
            분 걸릴 수 있습니다.
          </p>
        </div>
      </div>
    );
  }

  if (job.status === "failed") {
    const error = job.error ?? { code: "internal" as const, message: "" };
    return (
      <div className="mx-auto w-full max-w-xl space-y-4">
        <ConditionsSummary payload={job.payload} slo={job.slo} />
        <p className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-700 dark:bg-red-950 dark:text-red-400">
          {errorMessageFor(error)}
        </p>
        {error.code === "internal" && error.message && (
          <details className="text-xs text-neutral-500">
            <summary className="cursor-pointer">상세 로그</summary>
            <pre className="mt-2 overflow-x-auto whitespace-pre-wrap rounded-lg bg-neutral-900 p-3 text-neutral-100 dark:bg-black">
              {error.message}
            </pre>
          </details>
        )}
        <button
          type="button"
          onClick={onReset}
          className="rounded-lg bg-neutral-900 px-5 py-2.5 text-sm font-medium text-white dark:bg-white dark:text-neutral-900"
        >
          새 예측 시작
        </button>
      </div>
    );
  }

  const result = job.result!;
  const { vram, candidates, catalog_error, runtime } = result;

  if (showRanking) {
    return <RecommendationView job={job} onJobUpdate={setJob} onReset={onReset} />;
  }

  return (
    <div className="mx-auto w-full max-w-xl space-y-6">
      <ConditionsSummary payload={job.payload} slo={job.slo} />

      {job.cached && (
        <span className="inline-block rounded-full bg-blue-100 px-2.5 py-1 text-xs font-medium text-blue-800 dark:bg-blue-950 dark:text-blue-300">
          이전 실행 결과를 재사용했습니다
        </span>
      )}

      <div className="rounded-xl bg-neutral-900 p-6 text-center dark:bg-white">
        <p className="text-xs text-neutral-400 dark:text-neutral-600">예측 VRAM (지원 GPU 중 최대)</p>
        <p className="text-4xl font-bold text-white dark:text-neutral-900">{vram.required_vram_gb} GB</p>
      </div>

      <GpuVramTable vram={vram} />

      {candidates.length > 0 ? (
        <>
          <button
            type="button"
            onClick={() => setShowRanking(true)}
            className="w-full rounded-lg bg-neutral-900 px-5 py-2.5 text-sm font-medium text-white dark:bg-white dark:text-neutral-900"
          >
            인스턴스 추천 결과 보러가기
          </button>
          {runtime.status !== "ok" && (
            <RuntimeStatusNote status={runtime.status} message={runtime.error_message} />
          )}
        </>
      ) : catalog_error ? (
        // A real fetch failure, not "nothing fit" -- shown instead of the
        // generic no_candidates note so a network/AWS-side problem isn't
        // mistaken for "this region just doesn't sell these instances".
        <p className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-700 dark:bg-red-950 dark:text-red-400">
          AWS 가격 조회에 실패했습니다: {catalog_error}
        </p>
      ) : (
        <RuntimeStatusNote status={runtime.status} message={runtime.error_message} />
      )}
    </div>
  );
}
