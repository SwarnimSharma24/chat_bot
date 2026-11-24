"use client";

import React, { useState, useRef, useEffect } from "react";
import { ArrowUp } from "lucide-react";
import { useChat } from "@/context/ChatContext";

export default function ChatInput() {
  const { sendMessage, isLoading } = useChat();
  const [input, setInput] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea based on input content
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      const newHeight = Math.min(textareaRef.current.scrollHeight, 160);
      textareaRef.current.style.height = `${Math.max(newHeight, 46)}px`;
    }
  }, [input]);

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const query = input.trim();
    if (!query || isLoading) return;

    sendMessage(query);
    setInput("");

    // Reset textarea height
    if (textareaRef.current) {
      textareaRef.current.style.height = "46px";
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Send on Enter (without Shift)
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="w-full bg-gradient-to-t from-[var(--background)] via-[var(--background)] to-transparent pt-3 pb-3 sm:pb-5 px-3 sm:px-4">
      <div className="max-w-3xl w-full mx-auto">
        <form
          onSubmit={handleSubmit}
          className="relative flex items-end w-full rounded-2xl sm:rounded-3xl bg-white dark:bg-[#262628] border border-neutral-300 dark:border-neutral-700 shadow-md dark:shadow-none focus-within:border-neutral-500 dark:focus-within:border-neutral-500 transition-all p-1.5 sm:p-2"
        >
          {/* Auto-growing Textarea */}
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question..."
            disabled={isLoading}
            className="flex-1 max-h-40 min-h-[46px] py-2.5 px-3 bg-transparent text-sm sm:text-base text-neutral-900 dark:text-neutral-100 placeholder-neutral-400 dark:placeholder-neutral-500 resize-none focus:outline-none leading-relaxed"
          />

          {/* Send Button */}
          <div className="flex items-center gap-1.5 pb-1 pr-1 shrink-0">
            <button
              type="submit"
              disabled={!input.trim() || isLoading}
              aria-label="Send message"
              title="Send (Enter)"
              className={`w-9 h-9 sm:w-10 sm:h-10 rounded-xl sm:rounded-2xl flex items-center justify-center transition-all duration-150 active:scale-95 ${
                input.trim() && !isLoading
                  ? "bg-neutral-900 dark:bg-white text-white dark:text-neutral-900 hover:bg-neutral-800 dark:hover:bg-neutral-200 cursor-pointer shadow-xs"
                  : "bg-neutral-200 dark:bg-[#343438] text-neutral-400 dark:text-neutral-600 cursor-not-allowed"
              }`}
            >
              <ArrowUp className="w-4 h-4 sm:w-5 sm:h-5 stroke-[2.5]" />
            </button>
          </div>
        </form>

        {/* Disclaimer / Hint */}
        <div className="flex items-center justify-between text-[11px] text-neutral-500 dark:text-neutral-400 px-3 pt-2">
          <span>AI Chatbot can make mistakes. Verify important facts.</span>
          <span className="hidden sm:inline-flex items-center gap-1 text-[10px]">
            <kbd className="px-1.5 py-0.5 rounded bg-neutral-200 dark:bg-[#2c2c2e] border border-neutral-300 dark:border-neutral-700 font-mono">
              Enter
            </kbd>{" "}
            to send
          </span>
        </div>
      </div>
    </div>
  );
}
