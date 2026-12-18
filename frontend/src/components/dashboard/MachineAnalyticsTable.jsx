import { Cpu } from "lucide-react";
import { formatDateTime, formatPercent } from "../../utils/formatters";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  StatusBadge,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeaderCell,
  TableRow,
} from "../ui";

function getRateBadge(item) {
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

export function MachineAnalyticsTable({ machineAnalytics }) {
  const items = machineAnalytics?.items || [];

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Machine Prediction Breakdown</CardTitle>
          <CardDescription>
            Per-asset prediction counts and model-predicted failure rates (not physical fault diagnoses)
          </CardDescription>
        </div>
        <StatusBadge variant="info">{items.length} Machines</StatusBadge>
      </CardHeader>

      {items.length === 0 ? (
        <CardContent>
          <EmptyState
            icon={Cpu}
            title="No machines registered"
            description="Initialize the database seed machines to view per-machine analytics."
          />
        </CardContent>
      ) : (
        <TableContainer>
          <TableHead>
            <tr>
              <TableHeaderCell>Machine</TableHeaderCell>
              <TableHeaderCell>Type</TableHeaderCell>
              <TableHeaderCell className="text-right">Predictions</TableHeaderCell>
              <TableHeaderCell className="text-right">Failures</TableHeaderCell>
              <TableHeaderCell className="text-right">Failure Rate</TableHeaderCell>
              <TableHeaderCell>Rate Indicator</TableHeaderCell>
              <TableHeaderCell>Latest Prediction</TableHeaderCell>
            </tr>
          </TableHead>
          <TableBody>
            {items.map((item) => {
              const highRateRow = item.total_predictions > 0 && item.failure_rate >= 0.35;
              return (
                <TableRow
                  key={item.machine_id}
                  className={highRateRow ? "bg-rose-50/30 hover:bg-rose-50/50" : ""}
                >
                  <TableCell>
                    <div className="min-w-0">
                      <p className="font-medium text-slate-900 whitespace-nowrap">
                        {item.machine_name}
                      </p>
                      <p className="text-xs text-slate-500 font-mono">{item.machine_code}</p>
                    </div>
                  </TableCell>
                  <TableCell>
                    <StatusBadge variant="neutral" showDot={false}>
                      Type {item.machine_type}
                    </StatusBadge>
                  </TableCell>
                  <TableCell className="text-right tabular-nums font-medium">
                    {item.total_predictions.toLocaleString()}
                  </TableCell>
                  <TableCell className="text-right tabular-nums font-medium text-rose-700">
                    {item.predicted_failures.toLocaleString()}
                  </TableCell>
                  <TableCell className="text-right tabular-nums font-semibold text-slate-900">
                    {formatPercent(item.failure_rate, 1)}
                  </TableCell>
                  <TableCell>{getRateBadge(item)}</TableCell>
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
