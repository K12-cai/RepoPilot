/** @type {import('next').NextConfig} */
const nextConfig = {
  distDir: process.env.NODE_ENV === "development" ? ".next-dev" : ".next",
  output: "standalone",
  async rewrites() {
    const upstream = process.env.API_UPSTREAM ?? "http://127.0.0.1:18001";
    return [{ source: "/api/:path*", destination: `${upstream}/api/:path*` }];
  }
};

module.exports = nextConfig;
