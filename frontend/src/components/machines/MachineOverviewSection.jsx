import { Cpu, Eye } from "lucide-react";
import { formatDateTime } from "../../utils/formatters";
import {
  Button,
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

const TYPE_FILTERS = [
  { value: "", label: "All Types" },
  { value: "L", label: "Type L" },
  { value: "M", label: "Type M" },
  { value: "H", label: "Type H" },
];

export function MachineOverviewSection({
  machinesData,
  machineTypeFilter,
  onFilterChange,
  loading,
  error,
  onRetry,
  onSelectMachine,
}) {
  const items = machinesData?.items || [];
  const total = machinesData?.total ?? items.length;

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Registered Machines</CardTitle>
          <CardDescription>
            {machineTypeFilter
              ? `Showing ${total} registered Type ${machineTypeFilter} machine(s)`
              : `Total registered machines: ${total}`}
          </CardDescription>
        </div>

        <div
          className="inline-flex flex-wrap items-center rounded-lg bg-slate-100 p-1 border border-slate-200 gap-0.5"
          role="group"
          aria-label="Filter machines by type"
        >
          {TYPE_FILTERS.map((opt) => {
            const active = machineTypeFilter === opt.value;
            return (
              <button
                key={opt.value || "all"}
                type="button"
                onClick={() => onFilterChange(opt.value)}
                disabled={loading && active}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                  active
                    ? "bg-white text-slate-900 shadow-2xs border border-slate-200/80"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </CardHeader>

      {loading ? (
        <CardContent>
          <LoadingState message="Loading registered machines..." />
        </CardContent>
      ) : error ? (
        <CardContent>
          <ErrorState title="Could not load machines" message={error} onRetry={onRetry} />
        </CardContent>
      ) : items.length === 0 ? (
        <CardContent>
          <EmptyState
            icon={Cpu}
            title={
              machineTypeFilter
                ? `No Type ${machineTypeFilter} machines found`
                : "No machines registered"
            }
            description={
              machineTypeFilter
                ? "Try clearing the machine type filter to view all registered assets."
                : "No machines are currently stored in the database."
            }
            action={
              machineTypeFilter ? (
                <Button variant="outline" size="sm" onClick={() => onFilterChange("")}>
                  Show All Types
                </Button>
              ) : null
            }
          />
        </CardContent>
      ) : (
        <TableContainer>
          <TableHead>
            <tr>
              <TableHeaderCell>Machine Code</TableHeaderCell>
              <TableHeaderCell>Name</TableHeaderCell>
              <TableHeaderCell>Type</TableHeaderCell>
              <TableHeaderCell>Origin</TableHeaderCell>
              <TableHeaderCell className="text-right">Predictions</TableHeaderCell>
              <TableHeaderCell>Registered</TableHeaderCell>
              <TableHeaderCell className="text-right">Actions</TableHeaderCell>
            </tr>
          </TableHead>
          <TableBody>
            {items.map((machine) => (
              <TableRow key={machine.id}>
                <TableCell className="font-mono text-xs font-medium text-slate-900 whitespace-nowrap">
                  {machine.machine_code}
                </TableCell>
                <TableCell className="font-medium text-slate-900 whitespace-nowrap">
                  {machine.name}
                </TableCell>
                <TableCell>
                  <StatusBadge variant="info" showDot={false}>
                    Type {machine.machine_type}
                  </StatusBadge>
                </TableCell>
                <TableCell>
                  <StatusBadge variant="neutral" showDot={false}>
                    {machine.is_seed ? "Seed Asset" : "Custom"}
                  </StatusBadge>
                </TableCell>
                <TableCell className="text-right tabular-nums font-medium">
                  {machine.prediction_count.toLocaleString()}
                </TableCell>
                <TableCell className="text-xs text-slate-500 whitespace-nowrap">
                  {formatDateTime(machine.created_at)}
                </TableCell>
                <TableCell className="text-right whitespace-nowrap">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => onSelectMachine(machine.id)}
                  >
                    <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                    Details
                  </Button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </TableContainer>
      )}
    </Card>
  );
}
