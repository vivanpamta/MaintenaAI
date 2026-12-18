import { BarChart3 } from "lucide-react";
import { formatDateTime, formatPercent } from "../../utils/formatters";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  ErrorState,
  LoadingState,
  StatusBadge,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeaderCell,
  TableRow,
} from "../ui";

function getPredictedRateBadge(item) {
  if (item.total_predictions === 0) {
    return <StatusBadge variant="neutral">No Predictions</StatusBadge>;
  }
  if (item.failure_rate >= 0.35) {
    return <StatusBadge variant="failure">High Predicted Rate</StatusBadge>;
  }
  if (item.failure_rate >= 0.15) {
    return <StatusBadge variant="warning">Elevated Rate</StatusBadge>;
  }
  return <StatusBadge variant="healthy">Low Rate</StatusBadge>;
}

export function MachineAnalyticsSection({
  analyticsData,
  machineTypeFilter,
  loading,
  error,
  onRetry,
  onSelectMachine,
}) {
  const rawItems = analyticsData?.items || [];
  const items = machineTypeFilter
    ? rawItems.filter((item) => item.machine_type === machineTypeFilter)
    : rawItems;

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Per-Machine Prediction Analytics</CardTitle>
          <CardDescription>
            Historical model prediction statistics per asset (predicted failure rates reflect model outputs, not confirmed physical failures)
          </CardDescription>
        </div>
        <StatusBadge variant="info">{items.length} Assets</StatusBadge>
      </CardHeader>

      {loading ? (
        <CardContent>
          <LoadingState message="Loading per-machine analytics..." />
        </CardContent>
      ) : error ? (
        <CardContent>
          <ErrorState title="Could not load machine analytics" message={error} onRetry={onRetry} />
        </CardContent>
      ) : items.length === 0 ? (
        <CardContent>
          <EmptyState
            icon={BarChart3}
            title="No machine analytics available"
            description="No registered machines match the current selection."
          />
        </CardContent>
      ) : (
        <TableContainer>
          <TableHead>
            <tr>
              <TableHeaderCell>Machine</TableHeaderCell>
              <TableHeaderCell>Type</TableHeaderCell>
              <TableHeaderCell className="text-right">Total Predictions</TableHeaderCell>
              <TableHeaderCell className="text-right">Predicted Healthy</TableHeaderCell>
              <TableHeaderCell className="text-right">Predicted Failures</TableHeaderCell>
              <TableHeaderCell className="text-right">Predicted Failure Rate</TableHeaderCell>
              <TableHeaderCell>Status</TableHeaderCell>
              <TableHeaderCell>Latest Prediction</TableHeaderCell>
            </tr>
          </TableHead>
          <TableBody>
            {items.map((item) => {
              const hasPredictions = item.total_predictions > 0;
              return (
                <TableRow
                  key={item.machine_id}
                  className={
                    hasPredictions && item.failure_rate >= 0.35
                      ? "bg-rose-50/30 hover:bg-rose-50/50"
                      : ""
                  }
                >
                  <TableCell>
                    <button
                      type="button"
                      onClick={() => onSelectMachine(item.machine_id)}
                      className="text-left group cursor-pointer focus:outline-none"
                    >
                      <p className="font-medium text-slate-900 group-hover:text-blue-600 transition-colors whitespace-nowrap">
                        {item.machine_name}
                      </p>
                      <p className="text-xs text-slate-500 font-mono">{item.machine_code}</p>
                    </button>
                  </TableCell>
                  <TableCell>
                    <StatusBadge variant="neutral" showDot={false}>
                      Type {item.machine_type}
                    </StatusBadge>
                  </TableCell>
                  <TableCell className="text-right tabular-nums font-medium">
                    {item.total_predictions.toLocaleString()}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-emerald-700 font-medium">
                    {item.predicted_healthy.toLocaleString()}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-rose-700 font-medium">
                    {item.predicted_failures.toLocaleString()}
                  </TableCell>
                  <TableCell className="text-right tabular-nums font-semibold text-slate-900">
                    {hasPredictions ? formatPercent(item.failure_rate, 1) : "—"}
                  </TableCell>
                  <TableCell>{getPredictedRateBadge(item)}</TableCell>
                  <TableCell className="text-xs text-slate-500 whitespace-nowrap">
                    {formatDateTime(item.latest_prediction_at)}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </TableContainer>
      )}
    </Card>
  );
}
