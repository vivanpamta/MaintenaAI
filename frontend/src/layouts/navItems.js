import { Activity, Cpu, History, LayoutDashboard } from "lucide-react";

export const NAV_ITEMS = [
  {
    to: "/",
    label: "Dashboard",
    description: "System KPIs, failure rate overview, and recent trends.",
    icon: LayoutDashboard,
    end: true,
  },
  {
    to: "/predict",
    label: "New Prediction",
    description: "Run real-time failure probability inference from sensor inputs.",
    icon: Activity,
    end: false,
  },
  {
    to: "/machines",
    label: "Machines",
    description: "Inspect registered industrial machines and per-asset reliability.",
    icon: Cpu,
    end: false,
  },
  {
    to: "/history",
    label: "Prediction History",
    description: "Review, filter, and paginate logged maintenance predictions.",
    icon: History,
    end: false,
  },
];
