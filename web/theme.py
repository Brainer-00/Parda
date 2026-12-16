"""Offline interpretation of the selected orange/stone theme."""
import gradio as gr


def make_theme():
    theme = gr.themes.Base(
        primary_hue="orange", secondary_hue="orange", neutral_hue="stone",
        font=["Source Sans Pro", "Segoe UI", "Arial", "sans-serif"],
        font_mono=["IBM Plex Mono", "Consolas", "monospace"],
        radius_size="lg",
    )
    # Identical dark surfaces for both browser color preferences.
    values = dict(body_background_fill="#151311", body_text_color="#f5f5f4",
                  body_text_color_subdued="#a8a29e", background_fill_primary="#1c1917",
                  background_fill_secondary="#24201e", block_background_fill="#1c1917",
                  block_border_color="#39332e", block_label_text_color="#d6d3d1",
                  input_background_fill="#24201e", input_border_color="#44403c",
                  button_primary_background_fill="#f97316",
                  button_primary_background_fill_hover="#fb923c",
                  button_primary_text_color="#17120d",
                  button_secondary_background_fill="#292524",
                  button_secondary_text_color="#f5f5f4")
    return theme.set(**values, **{k+"_dark": v for k,v in values.items()})
