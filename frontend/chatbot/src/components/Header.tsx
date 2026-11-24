"use client";

import React, { useState } from "react";
import { Bot, Sun, Moon, RotateCcw, User, Check } from "lucide-react";
import { useTheme } from "@/context/ThemeContext";
import { useChat } from "@/context/ChatContext";

export default function Header() {
  const { theme, toggleTheme } = useTheme();
  const { clearMessages, messages } = useChat();
  const [showClearConfirm, setShowClearConfirm] = useState(false);

  const handleClear = () => {
    if (messages.length === 0) return;
    if (showClearConfirm) {
      clearMessages();
      setShowClearConfirm(false);
    } else {
      setShowClearConfirm(true);
      setTimeout(() => setShowClearConfirm(false), 3000);
    }
  };

  return (
    <header className="sticky top-0 z-40 w-full h-14 sm:h-16 px-3 sm:px-6 bg-[#f4f4f5]/90 dark:bg-[#1e1e1e]/90 backdrop-blur-md border-b border-neutral-300/80 dark:border-neutral-800 transition-colors duration-150 flex items-center justify-between">
      {/* Brand & Status */}
      <div className="flex items-center gap-2.5 sm:gap-3">
        <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-xl bg-neutral-800 dark:bg-[#2c2c2e] flex items-center justify-center text-white border border-neutral-700 shadow-xs">
          <Bot className="w-4 h-4 sm:w-5 sm:h-5 text-neutral-100" />
        </div>
        <div className="flex flex-col">
          <span className="font-semibold text-sm sm:text-base tracking-tight text-neutral-900 dark:text-neutral-100">
            Chatbot AI
          </span>
          <div className="flex items-center gap-1.5 text-[11px] text-neutral-500 dark:text-neutral-400">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
            </span>
            <span>Online</span>
          </div>
        </div>
      </div>

      {/* Actions: Clear Chat, Theme Toggle, Profile */}
      <div className="flex items-center gap-1.5 sm:gap-2">
        {/* New Chat / Clear Button */}
        {messages.length > 0 && (
          <button
            type="button"
            onClick={handleClear}
            title={showClearConfirm ? "Click again to confirm" : "Clear conversation"}
            aria-label="Clear chat"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium transition-all ${
              showClearConfirm
                ? "bg-rose-500/10 text-rose-500 border border-rose-500/30"
                : "bg-neutral-200 dark:bg-[#2c2c2e] hover:bg-neutral-300 dark:hover:bg-[#38383a] text-neutral-700 dark:text-neutral-300 border border-neutral-300 dark:border-neutral-700"
            }`}
          >
            {showClearConfirm ? (
              <>
                <Check className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Confirm?</span>
              </>
            ) : (
              <>
                <RotateCcw className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">New Chat</span>
              </>
            )}
          </button>
        )}

        {/* Dark / Light Theme Toggle */}
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          className="relative w-9 h-9 sm:w-10 sm:h-10 rounded-xl bg-neutral-200 dark:bg-[#2c2c2e] hover:bg-neutral-300 dark:hover:bg-[#38383a] text-neutral-700 dark:text-neutral-300 flex items-center justify-center transition-all active:scale-95 border border-neutral-300 dark:border-neutral-700"
        >
          {theme === "dark" ? (
            <Sun className="w-4 h-4 sm:w-4.5 sm:h-4.5 text-amber-400 transition-transform duration-200" />
          ) : (
            <Moon className="w-4 h-4 sm:w-4.5 sm:h-4.5 text-neutral-800 transition-transform duration-200" />
          )}
        </button>

        {/* User Profile Badge */}
        <div
          title="User Account"
          className="w-9 h-9 sm:w-10 sm:h-10 rounded-xl bg-neutral-200 dark:bg-[#2c2c2e] border border-neutral-300 dark:border-neutral-700 flex items-center justify-center text-neutral-700 dark:text-neutral-300 select-none"
        >
          <User className="w-4 h-4 sm:w-4.5 sm:h-4.5" />
        </div>
      </div>
    </header>
  );
}
