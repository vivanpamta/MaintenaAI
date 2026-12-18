export function FormField({
  label,
  htmlFor,
  unit,
  hint,
  error,
  children,
  className = "",
}) {
  return (
    <div className={`space-y-1.5 min-w-0 ${className}`}>
      <div className="flex items-center justify-between gap-2">
        {label && (
          <label htmlFor={htmlFor} className="block text-sm font-medium text-slate-700">
            {label}
          </label>
        )}
        {unit && (
          <span className="text-[11px] font-medium px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
            {unit}
          </span>
        )}
      </div>
      {children}
      {error ? (
        <p className="text-xs text-rose-600">{error}</p>
      ) : (
        hint && <p className="text-xs text-slate-500">{hint}</p>
      )}
    </div>
  );
}

const BASE_INPUT_CLASSES =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 shadow-2xs transition-colors focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20 disabled:bg-slate-100 disabled:text-slate-500";

export function Input({ className = "", error = false, ...props }) {
  const errorCls = error ? "border-rose-400 focus:border-rose-500 focus:ring-rose-500/20" : "";
  return <input className={`${BASE_INPUT_CLASSES} ${errorCls} ${className}`} {...props} />;
}

export function Select({ className = "", error = false, children, ...props }) {
  const errorCls = error ? "border-rose-400 focus:border-rose-500 focus:ring-rose-500/20" : "";
  return (
    <select className={`${BASE_INPUT_CLASSES} ${errorCls} ${className}`} {...props}>
      {children}
    </select>
  );
}
