/** @type {import('next').NextConfig} */
const nextConfig = {
  // Exported as static files and served by the FastAPI app under /ui.
  output: 'export',
  basePath: '/ui',
  trailingSlash: true,
  reactStrictMode: true,
  poweredByHeader: false,
  images: {
    unoptimized: true,
  },
}

export default nextConfig
