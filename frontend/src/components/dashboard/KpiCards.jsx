import { Activity, AlertTriangle, CheckCircle2, Cpu, Percent } from "lucide-react";
import { formatPercent } from "../../utils/formatters";
import { Card, CardContent } from "../ui";

export function KpiCards({ summary }) {
  const byType = summary?.machines_by_type || { L: 0, M: 0, H: 0 };
  const totalMachines = summary?.total_machines ?? 0;
  const totalPredictions = summary?.total_predictions ?? 0;
  const predictedFailures = summary?.predicted_failures ?? 0;
  const predictedHealthy = summary?.predicted_healthy ?? 0;
  const failureRate = summary?.failure_rate ?? 0;

  const cards = [
    {
      label: "Total Machines",
      value: totalMachines.toLocaleString(),
      subtext: `L: ${byType.L ?? 0} · M: ${byType.M ?? 0} · H: ${byType.H ?? 0}`,
      icon: Cpu,
      iconClass: "bg-blue-50 text-blue-600 border-blue-100",
    },
    {
      label: "Total Predictions",
      value: totalPredictions.toLocaleString(),
      subtext: totalPredictions === 0 ? "No evaluations logged" : "Persisted inferences",
      icon: Activity,
      iconClass: "bg-slate-100 text-slate-700 border-slate-200",
    },
    {
      label: "Predicted Failures",
      value: predictedFailures.toLocaleString(),
      subtext: predictedFailures > 0 ? "Flagged for inspection" : "No failures flagged",
      icon: AlertTriangle,
      iconClass:
        predictedFailures > 0
          ? "bg-rose-50 text-rose-600 border-rose-100"
          : "bg-slate-100 text-slate-500 border-slate-200",
    },
    {
      label: "Predicted Healthy",
      value: predictedHealthy.toLocaleString(),
      subtext: "Within operating bounds",
      icon: CheckCircle2,
      iconClass: "bg-emerald-50 text-emerald-600 border-emerald-100",
    },
    {
      label: "Overall Failure Rate",
      value: formatPercent(failureRate, 1),
      subtext: totalPredictions === 0 ? "Awaiting predictions" : `${predictedFailures} of ${totalPredictions} runs`,
      icon: Percent,
      iconClass:
        failureRate >= 0.25
          ? "bg-amber-50 text-amber-600 border-amber-100"
          : "bg-blue-50 text-blue-600 border-blue-100",
    },
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
      {cards.map((item) => {
        const Icon = item.icon;
        return (
          <Card key={item.label}>
            <CardContent className="p-4 sm:p-5">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-xs font-medium text-slate-500 truncate">{item.label}</p>
                  <p className="mt-1.5 text-2xl font-semibold text-slate-900 tabular-nums tracking-tight">
                    {item.value}
                  </p>
                </div>
                <div
                  className={`w-9 h-9 rounded-lg border flex items-center justify-center shrink-0 ${item.iconClass}`}
                >
                  <Icon className="w-4 h-4" aria-hidden="true" />
                </div>
              </div>
              <p className="mt-2.5 text-xs text-slate-500 truncate">{item.subtext}</p>
            </CardContent>
          </Card>
        );
      })}
    </div>
  );
}
