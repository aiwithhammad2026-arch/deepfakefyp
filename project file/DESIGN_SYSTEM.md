# Design System

Classic, minimal, professional. Dark theme is primary, light theme is the alternative. Accent: sky blue.

## Colors (starting values, adjust visually)

| Token | Dark | Light |
|---|---|---|
| `--bg` | `#0B1220` | `#F7F9FC` |
| `--surface` | `#121A2B` | `#FFFFFF` |
| `--surface-2` | `#18223A` | `#F0F4F9` |
| `--border` | `#243049` | `#DDE3EC` |
| `--text` | `#E8ECF3` | `#0F1B33` |
| `--text-muted` | `#8A96AD` | `#5B6780` |
| `--accent` | `#38BDF8` | `#0EA5E9` |
| `--success` (Real) | `#34D399` | `#059669` |
| `--danger` (Fake) | `#F87171` | `#DC2626` |
| `--warning` | `#FBBF24` | `#D97706` |

## Typography

- Font: Inter or system sans-serif fallback
- Page title 22px, section title 16px, body 14px, caption 12px
- No oversized headings

## Spacing and Shape

- Spacing scale: 4, 8, 12, 16, 24, 32
- Radius: 6px inputs and buttons, 10px cards
- Button and input height: 38px
- Borders 1px, shadows subtle and used sparingly

## Components

Sidebar, top header, metric tile, card, data table, badge (Real / Fake / Unavailable), upload zone, progress and loader, empty state, error state, confirmation dialog, chart theme (Plotly template matching tokens).

## Rules

- Same layout grid on every page
- Same icon set and size (for example Lucide or Material Symbols, 18px)
- No emoji navigation
- No random glow, heavy gradients or decorative animation
- Transitions 150 to 200ms, only on hover, focus and state changes
- Result colors must not be the only signal. Also show text labels.

## Responsive Breakpoints

- Desktop 1200px+
- Laptop 992 to 1199px
- Tablet 768 to 991px
- Mobile below 768px (sidebar collapses, cards stack, tables scroll horizontally)
