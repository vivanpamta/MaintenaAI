const VARIANT_CLASSES = {
  primary:
    "bg-blue-600 text-white border-transparent hover:bg-blue-700 focus-visible:ring-blue-500 shadow-xs",
  secondary:
    "bg-slate-800 text-white border-transparent hover:bg-slate-900 focus-visible:ring-slate-600 shadow-xs",
  outline:
    "bg-white text-slate-700 border-slate-300 hover:bg-slate-50 hover:text-slate-900 focus-visible:ring-blue-500 shadow-2xs",
  danger:
    "bg-rose-600 text-white border-transparent hover:bg-rose-700 focus-visible:ring-rose-500 shadow-xs",
};

const SIZE_CLASSES = {
  sm: "px-3 py-1.5 text-xs rounded-lg gap-1.5",
  md: "px-4 py-2 text-sm rounded-lg gap-2",
  lg: "px-5 py-2.5 text-sm rounded-xl gap-2",
};

export function Button({
  children,
  variant = "primary",
  size = "md",
  type = "button",
  className = "",
  disabled = false,
  ...props
}) {
  const variantCls = VARIANT_CLASSES[variant] || VARIANT_CLASSES.primary;
  const sizeCls = SIZE_CLASSES[size] || SIZE_CLASSES.md;

  return (
    <button
      type={type}
      disabled={disabled}
      className={`inline-flex items-center justify-center font-medium border transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-offset-2 disabled:opacity-50 disabled:pointer-events-none cursor-pointer ${variantCls} ${sizeCls} ${className}`}
      {...props}
    >
      {children}
    </button>
  );
}
