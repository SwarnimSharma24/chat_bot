"use client";

import React, { createContext, useContext, useState, useRef, useEffect, ReactNode } from "react";
import { chatApi } from "@/services";

export interface ChatSource {
  chunk_id: number;
  source: string;
  score: number;
  semantic_score?: number | null;
  keyword_score?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  sources?: ChatSource[];
  isError?: boolean;
}

interface ChatContextType {
  messages: ChatMessage[];
  isLoading: boolean;
  sendMessage: (query: string) => Promise<void>;
  clearMessages: () => void;
  retryLastMessage: () => Promise<void>;
  lastUserQuery: string;
}

const ChatContext = createContext<ChatContextType | undefined>(undefined);

function formatTime(): string {
  const now = new Date();
  return now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function ChatProvider({ children }: { children: ReactNode }) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [lastUserQuery, setLastUserQuery] = useState("");

  // Load chat history from localStorage on initial render
  useEffect(() => {
    try {
      const stored = localStorage.getItem("chatbot-messages");
      if (stored) {
        const parsed = JSON.parse(stored);
        if (Array.isArray(parsed) && parsed.length > 0) {
          setMessages(parsed);
        }
      }
    } catch {}
  }, []);

  // Save chat history to localStorage
  useEffect(() => {
    try {
      if (messages.length > 0) {
        localStorage.setItem("chatbot-messages", JSON.stringify(messages));
      } else {
        localStorage.removeItem("chatbot-messages");
      }
    } catch {}
  }, [messages]);

  const sendMessage = async (rawQuery: string) => {
    const query = rawQuery.trim();
    if (!query || isLoading) return;

    setLastUserQuery(query);

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      role: "user",
      content: query,
      timestamp: formatTime(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);

    try {
      const response = await chatApi(query);

      const answer = response?.answer || "No response received.";
      const sources: ChatSource[] = Array.isArray(response?.sources)
        ? response.sources
        : [];

      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        role: "assistant",
        content: answer,
        timestamp: formatTime(),
        sources: sources.length > 0 ? sources : undefined,
      };

      setMessages((prev) => [...prev, assistantMsg]);
    } catch (error: any) {
      console.error("Chat API Error:", error);

      let errorMessage = "Something went wrong while processing your question.";

      if (error?.response) {
        const status = error.response.status;
        const detail = error.response.data?.detail;

        if (status === 503) {
          const backendMessage =
            typeof detail === "string" ? detail : detail?.message;

          if (backendMessage?.toLowerCase().includes("ollama")) {
            errorMessage =
              "AI model is currently offline or unreachable. Please verify Ollama is running.";
          } else {
            errorMessage =
              "Inference service is busy. Please try again in a few moments.";
          }
        } else if (status === 401) {
          errorMessage = "Session authorization expired. Please refresh.";
        } else if (status === 422) {
          errorMessage = "Question validation failed. Please enter a valid query.";
        } else if (status >= 500) {
          errorMessage = "Internal backend error. Please check server logs.";
        } else {
          errorMessage =
            typeof detail === "string"
              ? detail
              : "Unable to process your request.";
        }
      } else if (error?.request) {
        errorMessage =
          "Could not reach backend server at http://127.0.0.1:3001. Ensure FastAPI is running.";
      } else {
        errorMessage = "Network or parsing error. Please try again.";
      }

      const errorMsg: ChatMessage = {
        id: `err-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        role: "assistant",
        content: errorMessage,
        timestamp: formatTime(),
        isError: true,
      };

      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  };

  const retryLastMessage = async () => {
    if (lastUserQuery && !isLoading) {
      await sendMessage(lastUserQuery);
    }
  };

  const clearMessages = () => {
    setMessages([]);
    setLastUserQuery("");
    try {
      localStorage.removeItem("chatbot-messages");
    } catch {}
  };

  return (
    <ChatContext.Provider
      value={{
        messages,
        isLoading,
        sendMessage,
        clearMessages,
        retryLastMessage,
        lastUserQuery,
      }}
    >
      {children}
    </ChatContext.Provider>
  );
}

export function useChat() {
  const context = useContext(ChatContext);
  if (!context) {
    throw new Error("useChat must be used within a ChatProvider");
  }
  return context;
}
