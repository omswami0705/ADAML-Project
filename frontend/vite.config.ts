/** Builds the React and Tailwind renderer with relative paths for Electron. */
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

export default defineConfig({ base: "./", plugins: [react(), tailwind()] });
