"use client"

import { useId } from "react"
import type { ImageContext } from "@/lib/api"
import { safeHttpUrl } from "@/lib/safe"

export function sourceUrlProblem(value: string): string | null {
  if (!value.trim()) return null
  return safeHttpUrl(value) ? null : "Enter a full web address starting with http:// or https://"
}

function Field({
  label,
  hint,
  error,
  children,
}: {
  label: string
  hint?: string
  error?: string | null
  children: (ids: { id: string; describedBy?: string }) => React.ReactNode
}) {
  const id = useId()
  const hintId = `${id}-hint`
  const errId = `${id}-err`
  const describedBy = [hint ? hintId : null, error ? errId : null].filter(Boolean).join(" ") || undefined
  return (
    <div className="space-y-1">
      <label htmlFor={id} className="block text-sm font-semibold">
        {label}
      </label>
      {children({ id, describedBy })}
      {hint && !error && (
        <p id={hintId} className="text-[0.8125rem] leading-snug text-ink-3">
          {hint}
        </p>
      )}
      {error && (
        <p id={errId} className="text-[0.8125rem] font-medium leading-snug text-critical">
          {error}
        </p>
      )}
    </div>
  )
}

export function ImageContextFields({
  value,
  onChange,
  fast,
  onFastChange,
  disabled,
}: {
  value: ImageContext
  onChange: (next: ImageContext) => void
  fast: boolean
  onFastChange: (fast: boolean) => void
  disabled?: boolean
}) {
  const set = (key: keyof ImageContext) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
    onChange({ ...value, [key]: e.target.value })
  const urlError = sourceUrlProblem(value.sourceUrl)

  return (
    <fieldset disabled={disabled} className="space-y-4">
      <legend className="mb-1 text-[0.9375rem] font-semibold">
        Context <span className="font-normal text-ink-3">(optional)</span>
      </legend>
      <Field label="Claim or caption" hint="What the post says the image shows. Enables the claim and fact checks.">
        {({ id, describedBy }) => (
          <textarea
            id={id}
            aria-describedby={describedBy}
            className="field min-h-20 resize-y"
            maxLength={2000}
            value={value.claim}
            onChange={set("claim")}
            placeholder="Flooding in central Tunis, March 2024"
          />
        )}
      </Field>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
        <Field label="Source or author">
          {({ id, describedBy }) => (
            <input
              id={id}
              aria-describedby={describedBy}
              className="field"
              maxLength={200}
              value={value.sourceName}
              onChange={set("sourceName")}
              placeholder="@newsdesk"
              autoComplete="off"
            />
          )}
        </Field>
        <Field label="Claimed location">
          {({ id, describedBy }) => (
            <input
              id={id}
              aria-describedby={describedBy}
              className="field"
              maxLength={200}
              value={value.claimedLocation}
              onChange={set("claimedLocation")}
              placeholder="Tunis, Tunisia"
              autoComplete="off"
            />
          )}
        </Field>
      </div>
      <Field label="Source URL" error={urlError}>
        {({ id, describedBy }) => (
          <input
            id={id}
            type="url"
            inputMode="url"
            aria-describedby={describedBy}
            aria-invalid={urlError ? true : undefined}
            className="field"
            maxLength={2048}
            value={value.sourceUrl}
            onChange={set("sourceUrl")}
            placeholder="https://example.com/post/123"
            autoComplete="off"
            spellCheck={false}
          />
        )}
      </Field>
      <label className="flex items-start gap-2.5 text-[0.9375rem]">
        <input
          type="checkbox"
          className="mt-1 size-4 shrink-0"
          checked={fast}
          onChange={(e) => onFastChange(e.target.checked)}
        />
        <span>
          <span className="font-semibold">Quick scan</span>
          <span className="block text-[0.8125rem] leading-snug text-ink-3">
            Pixel checks only (AI detector and error level analysis). Skips EXIF, claim, fact and source checks.
          </span>
        </span>
      </label>
    </fieldset>
  )
}

export function BatchClaimField({
  value,
  onChange,
  disabled,
}: {
  value: string
  onChange: (v: string) => void
  disabled?: boolean
}) {
  return (
    <fieldset disabled={disabled}>
      <Field label="Shared claim (optional)" hint="Checked against every image in the batch.">
        {({ id, describedBy }) => (
          <textarea
            id={id}
            aria-describedby={describedBy}
            className="field min-h-20 resize-y"
            maxLength={2000}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            placeholder="Photos from the protest on 14 January"
          />
        )}
      </Field>
    </fieldset>
  )
}

export function VideoIntervalField({
  value,
  onChange,
  disabled,
}: {
  value: number
  onChange: (v: number) => void
  disabled?: boolean
}) {
  const id = useId()
  return (
    <fieldset disabled={disabled} className="space-y-1">
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="text-sm font-semibold">
          Sample a frame every
        </label>
        <output htmlFor={id} className="font-mono text-sm tnum">
          {value.toFixed(1)} s
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={0.5}
        max={10}
        step={0.5}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
        aria-valuetext={`${value.toFixed(1)} seconds`}
      />
      <p className="text-[0.8125rem] leading-snug text-ink-3">Shorter intervals catch brief edits but take longer.</p>
    </fieldset>
  )
}
