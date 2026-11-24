"use client";

import React, { useRef, useEffect, useState } from "react";
import { ArrowDown, Bot } from "lucide-react";
import { useChat } from "@/context/ChatContext";
import { WelcomeState, MessageItem, ChatInput } from "@/components";

export default function MainPage() {
  const { messages, isLoading } = useChat();
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  // Track scroll position to show/hide "Scroll to bottom" button
  const handleScroll = () => {
    if (!scrollContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = scrollContainerRef.current;
    const isFarFromBottom = scrollHeight - scrollTop - clientHeight > 180;
    setShowScrollBottom(isFarFromBottom);
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  const hasMessages = messages.length > 0;

  return (
    <div className="flex-1 flex flex-col justify-between w-full h-[calc(100dvh-3.5rem)] sm:h-[calc(100dvh-4rem)] overflow-hidden relative bg-[var(--background)]">
      {/* Scrollable Messages Area */}
      <div
        ref={scrollContainerRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-3 sm:px-6 py-4 overscroll-contain"
      >
        <div className="max-w-3xl w-full mx-auto min-h-full flex flex-col">
          {!hasMessages ? (
            <WelcomeState />
          ) : (
            <div className="py-2">
              {messages.map((msg) => (
                <MessageItem key={msg.id} message={msg} />
              ))}

              {/* Thinking / Loading indicator (ONLY animated dots, dark grey style) */}
              {isLoading && (
                <div className="flex items-start gap-2.5 sm:gap-3.5 mb-5 animate-in fade-in duration-200">
                  <div className="w-7 h-7 sm:w-8 sm:h-8 rounded-xl bg-neutral-800 dark:bg-[#2c2c2e] text-white flex items-center justify-center shrink-0 border border-neutral-700 shadow-xs">
                    <Bot className="w-3.5 h-3.5 sm:w-4 sm:h-4 text-neutral-100" />
                  </div>
                  <div className="bg-white dark:bg-[#262628] border border-neutral-300 dark:border-neutral-700 px-4 py-3 rounded-2xl rounded-tl-xs shadow-xs flex items-center gap-1.5">
                    <span className="w-2 h-2 bg-neutral-400 dark:bg-neutral-400 rounded-full animate-bounce [animation-delay:-0.3s]"></span>
                    <span className="w-2 h-2 bg-neutral-400 dark:bg-neutral-400 rounded-full animate-bounce [animation-delay:-0.15s]"></span>
                    <span className="w-2 h-2 bg-neutral-400 dark:bg-neutral-400 rounded-full animate-bounce"></span>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} className="h-4" />
            </div>
          )}
        </div>
      </div>

      {/* Floating Scroll to Bottom Button */}
      {showScrollBottom && (
        <button
          type="button"
          onClick={scrollToBottom}
          aria-label="Scroll to latest message"
          title="Scroll to bottom"
          className="absolute bottom-24 right-4 sm:right-8 z-30 p-2.5 rounded-full bg-white dark:bg-[#2c2c2e] text-neutral-700 dark:text-neutral-200 border border-neutral-300 dark:border-neutral-700 shadow-lg hover:shadow-xl hover:scale-105 active:scale-95 transition-all animate-in fade-in zoom-in duration-150"
        >
          <ArrowDown className="w-4 h-4" />
        </button>
      )}

      {/* Sticky Bottom Input Bar */}
      <ChatInput />
    </div>
  );
}
