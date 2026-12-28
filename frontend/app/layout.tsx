import type { Metadata, Viewport } from "next"
import "./globals.css"

export const metadata: Metadata = {
  title: "TrustCheck: media forensics",
  description:
    "Check images, voice recordings and video for AI generation and editing, with the evidence behind every verdict.",
  referrer: "no-referrer",
  robots: { index: false, follow: false },
}

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#e8ecef",
  colorScheme: "light",
}

// The Content-Security-Policy <meta> is added to the exported HTML by
// scripts/inject-csp.mjs, which hashes the inline bootstrap scripts.
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
