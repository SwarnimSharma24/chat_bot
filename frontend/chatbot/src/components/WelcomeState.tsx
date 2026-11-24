"use client";

import React, { useEffect, useState } from "react";
import { Sparkles, Sun, Moon, Sunrise, Sunset } from "lucide-react";

export default function WelcomeState() {
  const [greeting, setGreeting] = useState("Hello");
  const [GreetingIcon, setGreetingIcon] = useState(() => Sparkles);

  useEffect(() => {
    const hour = new Date().getHours();
    if (hour >= 5 && hour < 12) {
      setGreeting("Good morning");
      setGreetingIcon(() => Sunrise);
    } else if (hour >= 12 && hour < 17) {
      setGreeting("Good afternoon");
      setGreetingIcon(() => Sun);
    } else if (hour >= 17 && hour < 22) {
      setGreeting("Good evening");
      setGreetingIcon(() => Sunset);
    } else {
      setGreeting("Good night");
      setGreetingIcon(() => Moon);
    }
  }, []);

  return (
    <div className="flex-1 flex flex-col items-center justify-center max-w-xl mx-auto px-4 py-12 text-center animate-in fade-in duration-200">
      {/* Icon Badge */}
      <div className="relative mb-6">
        <div className="w-16 h-16 sm:w-20 sm:h-20 rounded-3xl bg-neutral-200 dark:bg-[#28282b] border border-neutral-300 dark:border-neutral-700 flex items-center justify-center shadow-xs">
          <GreetingIcon className="w-8 h-8 sm:w-10 sm:h-10 text-neutral-700 dark:text-amber-400 transition-colors" />
        </div>
      </div>

      {/* Greeting Title */}
      <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-neutral-900 dark:text-neutral-100 mb-3">
        {greeting}!
      </h1>

      {/* Subtitle */}
      <p className="text-base sm:text-lg text-neutral-600 dark:text-neutral-400 max-w-sm mx-auto leading-relaxed">
        How can I help you today?
      </p>
    </div>
  );
}
