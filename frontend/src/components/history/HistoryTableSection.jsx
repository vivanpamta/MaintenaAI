import { ChevronLeft, ChevronRight, Eye, FilterX, History } from "lucide-react";
import { formatDateTime, formatPercent } from "../../utils/formatters";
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
  Select,
  StatusBadge,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeaderCell,
  TableRow,
} from "../ui";

export function HistoryTableSection({
  historyData,
  machines,
  machineFilter,
  labelFilter,
  pageSize,
  loading,
  error,
  onMachineFilterChange,
  onLabelFilterChange,
  onPageSizeChange,
  onClearFilters,
  onPageChange,
  onRetry,
  onSelectPrediction,
}) {
  const items = historyData?.items || [];
  const total = historyData?.total ?? 0;
  const page = historyData?.page ?? 1;
  const totalPages = historyData?.total_pages ?? 0;
  const hasNext = Boolean(historyData?.has_next);
  const hasPrev = Boolean(historyData?.has_prev);
  const hasActiveFilters = machineFilter !== "" || labelFilter !== "";
  const isOutOfRange = totalPages > 0 && page > totalPages && items.length === 0;

  return (
    <Card>
      <CardHeader className="flex-col items-stretch gap-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <CardTitle>Logged Predictions</CardTitle>
            <CardDescription>
              {total === 0
                ? "No persisted predictions matching current criteria"
                : `Showing ${items.length} of ${total.toLocaleString()} persisted prediction(s), newest first`}
            </CardDescription>
          </div>
          <StatusBadge variant="info">{total.toLocaleString()} Total</StatusBadge>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
          <div>
            <label htmlFor="history-machine-filter" className="block text-xs font-medium text-slate-600 mb-1">
              Machine
            </label>
            <Select
              id="history-machine-filter"
              value={machineFilter}
              disabled={loading}
              onChange={(e) => onMachineFilterChange(e.target.value)}
            >
              <option value="">All Machines</option>
              {machines.map((m) => (
                <option key={m.id} value={String(m.id)}>
                  {m.machine_code} — {m.name}
                </option>
              ))}
            </Select>
          </div>

          <div>
            <label htmlFor="history-label-filter" className="block text-xs font-medium text-slate-600 mb-1">
              Predicted Outcome
            </label>
            <Select
              id="history-label-filter"
              value={labelFilter}
              disabled={loading}
              onChange={(e) => onLabelFilterChange(e.target.value)}
            >
              <option value="">All Outcomes</option>
              <option value="1">Failure (1)</option>
              <option value="0">Healthy (0)</option>
            </Select>
          </div>

          <div>
            <label htmlFor="history-page-size" className="block text-xs font-medium text-slate-600 mb-1">
              Rows per Page
            </label>
            <Select
              id="history-page-size"
              value={String(pageSize)}
              disabled={loading}
              onChange={(e) => onPageSizeChange(Number(e.target.value))}
            >
              <option value="10">10 per page</option>
              <option value="20">20 per page</option>
              <option value="50">50 per page</option>
            </Select>
          </div>

          <div className="flex items-end">
            <Button
              type="button"
              variant="outline"
              size="md"
              className="w-full"
              disabled={!hasActiveFilters || loading}
              onClick={onClearFilters}
            >
              <FilterX className="w-4 h-4" aria-hidden="true" />
              Clear Filters
            </Button>
          </div>
        </div>
      </CardHeader>

      {loading ? (
        <CardContent>
          <LoadingState message="Loading prediction history..." />
        </CardContent>
      ) : error ? (
        <CardContent>
          <ErrorState title="Could not load prediction history" message={error} onRetry={onRetry} />
        </CardContent>
      ) : isOutOfRange ? (
        <CardContent>
          <EmptyState
            icon={History}
            title="Requested page is out of range"
            description={`Page ${page} exceeds the ${totalPages} available page(s).`}
            action={
              <Button variant="outline" size="sm" onClick={() => onPageChange(1)}>
                Return to Page 1
              </Button>
            }
          />
        </CardContent>
      ) : items.length === 0 ? (
        <CardContent>
          <EmptyState
            icon={History}
            title={hasActiveFilters ? "No matching predictions found" : "No prediction history yet"}
            description={
              hasActiveFilters
                ? "Try adjusting or clearing your machine or outcome filters."
                : "Submitted predictions from the New Prediction page will appear here."
            }
            action={
              hasActiveFilters ? (
                <Button variant="outline" size="sm" onClick={onClearFilters}>
                  Clear Filters
                </Button>
              ) : null
            }
          />
        </CardContent>
      ) : (
        <>
          <TableContainer>
            <TableHead>
              <tr>
                <TableHeaderCell>ID</TableHeaderCell>
                <TableHeaderCell>Timestamp</TableHeaderCell>
                <TableHeaderCell>Machine</TableHeaderCell>
                <TableHeaderCell>Type</TableHeaderCell>
                <TableHeaderCell className="text-right">Probability</TableHeaderCell>
                <TableHeaderCell>Outcome</TableHeaderCell>
                <TableHeaderCell>Model</TableHeaderCell>
                <TableHeaderCell className="text-right">Details</TableHeaderCell>
              </tr>
            </TableHead>
            <TableBody>
              {items.map((item) => {
                const isFailure = item.predicted_label === 1;
                return (
                  <TableRow key={item.id}>
                    <TableCell className="font-mono text-xs font-medium text-slate-700 whitespace-nowrap">
                      #{item.id}
                    </TableCell>
                    <TableCell className="text-xs text-slate-600 whitespace-nowrap">
                      {formatDateTime(item.predicted_at)}
                    </TableCell>
                    <TableCell>
                      {item.machine_code ? (
                        <div className="min-w-0">
                          <p className="font-medium text-slate-900 whitespace-nowrap">
                            {item.machine_name || item.machine_code}
                          </p>
                          <p className="text-xs text-slate-500 font-mono">{item.machine_code}</p>
                        </div>
                      ) : (
                        <span className="text-xs font-medium text-slate-500 whitespace-nowrap">
                          Ad-hoc Prediction
                        </span>
                      )}
                    </TableCell>
                    <TableCell>
                      <StatusBadge variant="neutral" showDot={false}>
                        Type {item.machine_type}
                      </StatusBadge>
                    </TableCell>
                    <TableCell className="text-right tabular-nums font-semibold text-slate-900">
                      {formatPercent(item.failure_probability, 1)}
                    </TableCell>
                    <TableCell>
                      <StatusBadge variant={isFailure ? "failure" : "healthy"}>
                        {item.prediction}
                      </StatusBadge>
                    </TableCell>
                    <TableCell className="text-xs text-slate-600 whitespace-nowrap">
                      {item.model_name}
                    </TableCell>
                    <TableCell className="text-right whitespace-nowrap">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => onSelectPrediction(item.id)}
                      >
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                        Inspect
                      </Button>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </TableContainer>

          <div className="px-5 py-3.5 border-t border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 bg-slate-50/50 rounded-b-xl">
            <p className="text-xs text-slate-600 tabular-nums">
              Page <span className="font-semibold text-slate-900">{page}</span> of{" "}
              <span className="font-semibold text-slate-900">{totalPages}</span> ·{" "}
              <span className="font-semibold text-slate-900">{total.toLocaleString()}</span> total record(s)
            </p>
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={!hasPrev || loading}
                onClick={() => onPageChange(page - 1)}
              >
                <ChevronLeft className="w-4 h-4" aria-hidden="true" />
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={!hasNext || loading}
                onClick={() => onPageChange(page + 1)}
              >
                Next
                <ChevronRight className="w-4 h-4" aria-hidden="true" />
              </Button>
            </div>
          </div>
        </>
      )}
    </Card>
  );
}
