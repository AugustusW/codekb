import { ReactNode, useRef, useState } from "react";
import Tooltip from "@cloudscape-design/components/tooltip";

/**
 * Shows `reason` in a tooltip while the wrapped control is hovered or focused,
 * for controls that have no `disabledReason` of their own (Button does).
 * Renders the children unchanged when there is no reason. Pass
 * `focusable={false}` when the wrapper sits inside a link or another focusable
 * element, so it isn't a second tab stop.
 */
export default function DisabledTooltip({
  reason,
  focusable = true,
  children,
}: {
  reason?: string;
  focusable?: boolean;
  children: ReactNode;
}) {
  const trackRef = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  if (!reason) return <>{children}</>;
  return (
    <span
      ref={trackRef}
      tabIndex={focusable ? 0 : undefined}
      aria-label={focusable ? reason : undefined}
      style={{ display: "inline-block" }}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
    >
      {children}
      {open && (
        <Tooltip
          content={reason}
          getTrack={() => trackRef.current}
          position="top"
          onEscape={() => setOpen(false)}
        />
      )}
    </span>
  );
}
