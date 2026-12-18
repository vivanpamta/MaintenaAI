export function Card({ children, className = "" }) {
  return (
    <section
      className={`bg-white border border-slate-200/90 rounded-xl shadow-xs min-w-0 ${className}`}
    >
      {children}
    </section>
  );
}

export function CardHeader({ children, className = "" }) {
  return (
    <div
      className={`px-5 py-4 border-b border-slate-100 flex flex-wrap items-start justify-between gap-3 ${className}`}
    >
      {children}
    </div>
  );
}

export function CardTitle({ children, className = "" }) {
  return (
    <h2 className={`text-base font-semibold text-slate-900 tracking-tight ${className}`}>
      {children}
    </h2>
  );
}

export function CardDescription({ children, className = "" }) {
  return <p className={`text-xs text-slate-500 mt-0.5 ${className}`}>{children}</p>;
}

export function CardContent({ children, className = "" }) {
  return <div className={`p-5 ${className}`}>{children}</div>;
}
