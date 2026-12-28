"use client"

import { Component, type ReactNode } from "react"

/** Keeps a rendering fault in one report from blanking the whole bench. */
export class ReportBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: unknown) {
    console.error("Report rendering failed", error)
  }

  render() {
    if (this.state.failed) {
      return (
        <div role="alert" className="sheet border-critical/40 bg-critical-tint p-5 text-critical">
          <p className="font-semibold">This report could not be displayed</p>
          <p className="mt-0.5 text-[0.9375rem] text-ink">
            The server sent data in a shape this page does not understand. Run the analysis again, or open it from case history.
          </p>
        </div>
      )
    }
    return this.props.children
  }
}
