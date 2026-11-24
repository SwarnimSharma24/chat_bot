import type { Metadata, Viewport } from "next";
import Header from "@/components/Header";
import { ThemeProvider } from "@/context/ThemeContext";
import { ChatProvider } from "@/context/ChatContext";
import "./globals.css";

export const metadata: Metadata = {
  title: "Chatbot AI | Intelligent Assistant",
  description: "Next.js RAG Chatbot powered by FastAPI and FAISS",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 1,
  userScalable: false,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f4f4f5" },
    { media: "(prefers-color-scheme: dark)", color: "#1e1e1e" },
  ],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className="h-full antialiased dark"
    >
      <body className="h-full flex flex-col bg-[var(--background)] text-[var(--foreground)] overscroll-none">
        <ThemeProvider>
          <ChatProvider>
            <Header />
            <main className="flex-1 flex flex-col min-h-0 w-full bg-[var(--background)]">
              {children}
            </main>
          </ChatProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
