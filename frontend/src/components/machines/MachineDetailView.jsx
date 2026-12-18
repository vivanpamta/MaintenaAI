import { Activity, ArrowLeft, Info } from "lucide-react";
import { Link } from "react-router-dom";
import { formatDateTime, formatPercent } from "../../utils/formatters";
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorState,
  LoadingState,
  StatusBadge,
} from "../ui";

export function MachineDetailView({
  machine,
  loading,
  error,
  onBack,
  onRetry,
}) {
  const hasPredictions = (machine?.prediction_count ?? 0) > 0;
  const computedFailureRate = hasPredictions
    ? machine.failure_count / machine.prediction_count
    : null;
  const predictedHealthy = hasPredictions
    ? machine.prediction_count - machine.failure_count
    : 0;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Button variant="outline" size="sm" onClick={onBack}>
          <ArrowLeft className="w-4 h-4" aria-hidden="true" />
          Back to Machines
        </Button>

        {machine && (
          <Link to="/predict">
            <Button variant="primary" size="sm">
              <Activity className="w-4 h-4" aria-hidden="true" />
              Run Prediction
            </Button>
          </Link>
        )}
      </div>

      <Card>
        {loading ? (
          <CardContent>
            <LoadingState message="Loading machine details..." />
          </CardContent>
        ) : error ? (
          <CardContent>
            <ErrorState title="Could not load machine details" message={error} onRetry={onRetry} />
          </CardContent>
        ) : !machine ? null : (
          <>
            <CardHeader>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle>{machine.name}</CardTitle>
                  <StatusBadge variant="info" showDot={false}>
                    Type {machine.machine_type}
                  </StatusBadge>
                  <StatusBadge variant="neutral" showDot={false}>
                    {machine.is_seed ? "Seed Asset" : "Custom"}
                  </StatusBadge>
                </div>
                <CardDescription className="font-mono mt-1">
                  Code: {machine.machine_code} · ID #{machine.id}
                </CardDescription>
              </div>
              {hasPredictions ? (
                <StatusBadge variant={computedFailureRate >= 0.35 ? "failure" : computedFailureRate >= 0.15 ? "warning" : "healthy"}>
                  {formatPercent(computedFailureRate, 1)} Predicted Rate
                </StatusBadge>
              ) : (
                <StatusBadge variant="neutral">No Predictions Yet</StatusBadge>
              )}
            </CardHeader>

            <CardContent className="space-y-5">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Total Predictions</p>
                  <p className="mt-1 text-2xl font-semibold text-slate-900 tabular-nums">
                    {machine.prediction_count.toLocaleString()}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Predicted Failures</p>
                  <p className="mt-1 text-2xl font-semibold text-rose-700 tabular-nums">
                    {machine.failure_count.toLocaleString()}
                  </p>
                  <p className="mt-1 text-xs text-slate-500 tabular-nums">
                    {predictedHealthy.toLocaleString()} predicted healthy
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Predicted Failure Rate</p>
                  <p className="mt-1 text-2xl font-semibold text-slate-900 tabular-nums">
                    {hasPredictions ? formatPercent(computedFailureRate, 1) : "—"}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    {hasPredictions ? "Model-predicted share" : "No predictions evaluated"}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <p className="text-xs font-medium text-slate-500">Latest Prediction</p>
                  <p className="mt-1 text-sm font-semibold text-slate-900">
                    {formatDateTime(machine.latest_prediction_at)}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    Registered: {formatDateTime(machine.created_at)}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50/60 px-3.5 py-2.5 text-xs text-slate-600 flex items-start gap-2">
                <Info className="w-4 h-4 mt-0.5 shrink-0 text-slate-400" aria-hidden="true" />
                <span>
                  Prediction counts and failure rates summarize persisted ML model outputs linked to this machine, not confirmed physical fault logs.
                </span>
              </div>
            </CardContent>
          </>
        )}
      </Card>
    </div>
  );
}
