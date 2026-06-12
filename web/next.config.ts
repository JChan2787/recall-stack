import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Pure client-side curation panel hitting the FastAPI service on 5560 directly
  // (CORS allowed service-side). No server-side rendering of recall data needed.
  reactStrictMode: true,
};

export default nextConfig;
