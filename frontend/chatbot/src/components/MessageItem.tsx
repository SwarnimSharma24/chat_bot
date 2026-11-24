"use client";

import React, { useState } from "react";
import { Bot, User, Copy, Check, AlertTriangle } from "lucide-react";
import { ChatMessage } from "@/context/ChatContext";

interface MessageItemProps {
  message: ChatMessage;
}

export default function MessageItem({ message }: MessageItemProps) {
  const [copied, setCopied] = useState(false);

  const isUser = message.role === "user";
  const isError = message.isError;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {}
  };

  // Format content with lightweight markdown-like styling (paragraphs, code blocks, bold)
  const renderFormattedContent = (content: string) => {
    if (content.includes("```")) {
      const parts = content.split(/(```[\s\S]*?```)/g);
      return parts.map((part, index) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const lines = part.slice(3, -3).trim().split("\n");
          const language = lines[0].match(/^[a-zA-Z0-9_-]+$/) ? lines[0] : "";
          const code = language ? lines.slice(1).join("\n") : lines.join("\n");

          return (
            <div
              key={index}
              className="my-3 rounded-xl overflow-hidden bg-[#18181a] text-neutral-200 border border-neutral-700 text-xs sm:text-sm font-mono shadow-md"
            >
              {language && (
                <div className="px-3.5 py-1.5 bg-[#202023] text-[11px] text-neutral-400 font-semibold border-b border-neutral-700 flex items-center justify-between">
                  <span>{language}</span>
                </div>
              )}
              <pre className="p-3.5 overflow-x-auto whitespace-pre">
                <code>{code}</code>
              </pre>
            </div>
          );
        }
        return <span key={index}>{renderParagraphs(part)}</span>;
      });
    }

    return renderParagraphs(content);
  };

  const renderParagraphs = (text: string) => {
    const paragraphs = text.split("\n\n");
    return paragraphs.map((para, i) => {
      const lines = para.split("\n");
      return (
        <p key={i} className={i > 0 ? "mt-2.5" : ""}>
          {lines.map((line, j) => {
            const isBullet = line.trim().startsWith("- ") || line.trim().startsWith("* ");
            const lineContent = isBullet ? line.trim().slice(2) : line;

            return (
              <span key={j} className={isBullet ? "block pl-4 relative my-1" : "block"}>
                {isBullet && (
                  <span className="absolute left-0 top-1.5 w-1.5 h-1.5 rounded-full bg-neutral-500 dark:bg-neutral-400" />
                )}
                {formatBoldAndInlineCode(lineContent)}
              </span>
            );
          })}
        </p>
      );
    });
  };

  const formatBoldAndInlineCode = (str: string) => {
    const tokens = str.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
    return tokens.map((token, idx) => {
      if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
        return (
          <code
            key={idx}
            className="px-1.5 py-0.5 mx-0.5 rounded-md bg-neutral-200 dark:bg-[#18181a] text-neutral-900 dark:text-neutral-200 font-mono text-[13px] border border-neutral-300 dark:border-neutral-700"
          >
            {token.slice(1, -1)}
          </code>
        );
      }
      if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
        return (
          <strong key={idx} className="font-semibold text-neutral-900 dark:text-neutral-100">
            {token.slice(2, -2)}
          </strong>
        );
      }
      return token;
    });
  };

  return (
    <div
      className={`group flex items-start gap-2.5 sm:gap-3.5 mb-5 ${
        isUser ? "flex-row-reverse" : "flex-row"
      }`}
    >
      {/* Avatar */}
      <div
        className={`w-7 h-7 sm:w-8 sm:h-8 rounded-xl flex items-center justify-center shrink-0 select-none ${
          isUser
            ? "bg-neutral-700 text-white"
            : isError
            ? "bg-rose-600 text-white"
            : "bg-neutral-800 dark:bg-[#2c2c2e] text-white border border-neutral-700"
        }`}
      >
        {isUser ? (
          <User className="w-3.5 h-3.5 sm:w-4 sm:h-4" />
        ) : isError ? (
          <AlertTriangle className="w-3.5 h-3.5 sm:w-4 sm:h-4" />
        ) : (
          <Bot className="w-3.5 h-3.5 sm:w-4 sm:h-4 text-neutral-100" />
        )}
      </div>

      {/* Bubble Container */}
      <div className={`flex flex-col max-w-[85%] sm:max-w-[78%] ${isUser ? "items-end" : "items-start"}`}>
        {/* Message Card */}
        <div
          className={`relative px-4 py-3 sm:px-4.5 sm:py-3.5 rounded-2xl text-sm leading-relaxed transition-all ${
            isUser
              ? "bg-neutral-800 dark:bg-[#2d2d30] text-white rounded-tr-xs shadow-xs border border-neutral-700"
              : isError
              ? "bg-rose-500/10 text-rose-500 border border-rose-500/30 rounded-tl-xs shadow-xs"
              : "bg-white dark:bg-[#262628] text-neutral-900 dark:text-neutral-100 border border-neutral-300 dark:border-neutral-700/80 rounded-tl-xs shadow-xs"
          }`}
        >
          {renderFormattedContent(message.content)}
        </div>

        {/* Footer: Timestamp & Copy Button */}
        <div className="flex items-center gap-2 mt-1 px-1 text-[11px] text-neutral-500 dark:text-neutral-400 select-none">
          <span>{message.timestamp}</span>

          {!isUser && !isError && (
            <button
              type="button"
              onClick={handleCopy}
              title="Copy message"
              aria-label="Copy message"
              className="opacity-0 group-hover:opacity-100 transition-opacity p-0.5 hover:text-neutral-700 dark:hover:text-neutral-200 flex items-center gap-1"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-emerald-500" />
                  <span className="text-[10px] text-emerald-500 font-medium">Copied</span>
                </>
              ) : (
                <Copy className="w-3 h-3" />
              )}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
