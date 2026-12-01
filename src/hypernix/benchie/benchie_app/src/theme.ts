// Benchie's colours: black, white and greys. Red is for animation only —
// the spinner and the pulse on a running progress bar — never for text,
// borders or results, so a red cell on screen always means "working".

export const palette = {
  black: "#000000",
  white: "#ffffff",
  grey1: "#d4d4d4",
  grey2: "#9e9e9e",
  grey3: "#6b6b6b",
  grey4: "#3a3a3a",
  grey5: "#1c1c1c",
  red: "#e10600",
  redDim: "#7a0300",
} as const

export const theme = {
  background: palette.black,
  panel: palette.black,
  selection: palette.grey5,
  border: palette.grey4,
  borderFocused: palette.white,
  text: palette.white,
  textDim: palette.grey2,
  textMuted: palette.grey3,
  hint: palette.grey3,
  // Animation only.
  pulse: palette.red,
  pulseDim: palette.redDim,
} as const

// The colours text may use: everything but the animation reds.
export const TEXT_COLOURS: readonly string[] = [palette.white, palette.grey1, palette.grey2, palette.grey3, palette.grey4]
