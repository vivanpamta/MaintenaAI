export function TableContainer({ children, className = "" }) {
  return (
    <div className={`w-full overflow-x-auto ${className}`}>
      <table className="w-full text-left border-collapse text-sm">{children}</table>
    </div>
  );
}

export function TableHead({ children }) {
  return (
    <thead className="bg-slate-50/90 border-y border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
      {children}
    </thead>
  );
}

export function TableHeaderCell({ children, className = "" }) {
  return <th className={`px-4 py-3 whitespace-nowrap ${className}`}>{children}</th>;
}

export function TableBody({ children }) {
  return <tbody className="divide-y divide-slate-100 bg-white">{children}</tbody>;
}

export function TableRow({ children, className = "" }) {
  return <tr className={`hover:bg-slate-50/70 transition-colors ${className}`}>{children}</tr>;
}

export function TableCell({ children, className = "" }) {
  return <td className={`px-4 py-3 text-slate-700 align-middle ${className}`}>{children}</td>;
}
