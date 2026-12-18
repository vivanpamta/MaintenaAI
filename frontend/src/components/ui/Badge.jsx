const STATUS_STYLES = {
  healthy: "bg-emerald-50 text-emerald-700 border-emerald-200",
  failure: "bg-rose-50 text-rose-700 border-rose-200",
  warning: "bg-amber-50 text-amber-700 border-amber-200",
  info: "bg-blue-50 text-blue-700 border-blue-200",
  neutral: "bg-slate-100 text-slate-700 border-slate-200",
};

const DOT_STYLES = {
  healthy: "bg-emerald-500",
  failure: "bg-rose-500",
  warning: "bg-amber-500",
  info: "bg-blue-500",
  neutral: "bg-slate-400",
};

export function StatusBadge({
  children,
  variant = "neutral",
  showDot = true,
  className = "",
}) {
  const badgeStyle = STATUS_STYLES[variant] || STATUS_STYLES.neutral;
  const dotStyle = DOT_STYLES[variant] || DOT_STYLES.neutral;

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium border whitespace-nowrap ${badgeStyle} ${className}`}
    >
      {showDot && <span className={`w-1.5 h-1.5 rounded-full ${dotStyle}`} aria-hidden="true" />}
      {children}
    </span>
  );
}
