import { Menu } from "lucide-react";
import { useLocation } from "react-router-dom";
import { StatusBadge } from "../components/ui";
import { NAV_ITEMS } from "./navItems";

export function TopHeader({ onOpenMenu }) {
  const { pathname } = useLocation();
  const activeRoute = NAV_ITEMS.find((item) =>
    item.end ? pathname === item.to : pathname.startsWith(item.to)
  );
  const currentTitle = activeRoute ? activeRoute.label : "Page Not Found";

  return (
    <header className="sticky top-0 z-20 h-14 bg-white/95 backdrop-blur border-b border-slate-200 px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-3">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMenu}
          className="lg:hidden p-2 -ml-2 rounded-lg text-slate-600 hover:text-slate-900 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          aria-label="Open navigation menu"
        >
          <Menu className="w-5 h-5" />
        </button>
        <div className="flex items-center gap-2 text-sm min-w-0">
          <span className="hidden sm:inline text-slate-400 font-medium">MaintenaAI</span>
          <span className="hidden sm:inline text-slate-300">/</span>
          <span className="font-semibold text-slate-800 truncate">{currentTitle}</span>
        </div>
      </div>

      <div className="hidden sm:flex items-center gap-2 shrink-0">
        <StatusBadge variant="info">Industrial Monitoring</StatusBadge>
      </div>
    </header>
  );
}
