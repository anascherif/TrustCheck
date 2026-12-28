/** Evidence tag with an eyelet: the TrustCheck mark. */
export function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden className={className}>
      <path d="M9 4h19a1 1 0 0 1 1 1v22a1 1 0 0 1-1 1H9l-6-6V10z" fill="var(--color-tag)" stroke="var(--color-tag-ink)" strokeWidth="1.5" strokeLinejoin="round" />
      <circle cx="9" cy="16" r="2.4" fill="var(--color-bench)" stroke="var(--color-tag-ink)" strokeWidth="1.5" />
      <path d="M15 16.5l3 3 6-7" fill="none" stroke="var(--color-tag-ink)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
