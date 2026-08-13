"use client";

import { Bot, ChevronLeft, ChevronRight, LayoutDashboard, Settings, Sparkles, UserRound } from "lucide-react";
import { motion } from "framer-motion";

const navItems = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "assistant", label: "Assistant", icon: Bot },
  { id: "profile", label: "Profile", icon: UserRound },
  { id: "settings", label: "Settings", icon: Settings },
];

interface SidebarProps {
  activeView: string;
  collapsed: boolean;
  isPro: boolean;
  onNavigate: (view: string) => void;
  onOpenPricing: () => void;
  onToggle: () => void;
}

export function Sidebar({ activeView, collapsed, isPro, onNavigate, onOpenPricing, onToggle }: SidebarProps) {
  return (
    <aside
      className={`fixed bottom-6 left-6 top-6 z-40 hidden flex-col rounded-[32px] border border-white/10 bg-black/20 p-4 shadow-[0_24px_70px_rgba(15,23,42,0.08)] backdrop-blur-xl transition-[width] duration-300 lg:flex ${
        collapsed ? "w-24" : "w-72"
      }`}
    >
      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={() => onNavigate("dashboard")}
          className="flex min-w-0 items-center gap-3 rounded-2xl p-2 text-left transition hover:bg-white/5"
        >
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-white text-sm font-semibold text-slate-900">
            P
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-white">PrioryxAI</p>
              <p className="truncate text-xs text-slate-400">Student command OS</p>
            </div>
          )}
        </button>

        <button
          type="button"
          onClick={onToggle}
          className="rounded-2xl border border-white/10 bg-white/5 p-2 text-slate-400 transition hover:border-white/20 hover:text-white"
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}
        </button>
      </div>

      <nav className="mt-8 space-y-1.5">
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = activeView === item.id;

          return (
            <button
              type="button"
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={`group relative flex w-full items-center gap-3 overflow-hidden rounded-2xl px-3 py-3 text-sm transition ${
                active ? "text-white" : "text-slate-400 hover:bg-white/5 hover:text-white"
              }`}
            >
              {active && (
                <motion.span
                  layoutId="sidebar-active"
                  className="absolute inset-0 rounded-2xl bg-white/10"
                  transition={{ duration: 0.2 }}
                />
              )}
              <Icon className="relative z-10 shrink-0" size={18} />
              {!collapsed && <span className="relative z-10 truncate font-medium">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      <div className="mt-auto space-y-3">
        <div className="rounded-[28px] border border-white/10 bg-white/5 p-4">
          {!collapsed ? (
            <>
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-slate-400">Your workspace</p>
              <p className="mt-3 text-sm leading-6 text-slate-400">Stay ahead of every deadline with AI-ranked priorities.</p>
            </>
          ) : (
            <div className="flex justify-center">
              <span className="rounded-2xl bg-white/20 px-3 py-2 text-sm font-semibold text-white">AI</span>
            </div>
          )}
        </div>

        {isPro ? (
          <div className={`inline-flex w-full items-center justify-center gap-2 rounded-2xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm font-semibold text-emerald-400`}>
            <Sparkles size={14} />
            {!collapsed && "Pro Active"}
          </div>
        ) : (
          <button
            type="button"
            onClick={onOpenPricing}
            className={`inline-flex w-full items-center justify-center gap-2 rounded-2xl bg-white px-4 py-3 text-sm font-semibold text-slate-900 transition hover:bg-slate-200 ${
              collapsed ? "px-0" : ""
            }`}
          >
            <Sparkles size={16} />
            {!collapsed && "Upgrade"}
          </button>
        )}
      </div>
    </aside>
  );
}
