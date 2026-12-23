import unittest
from unittest.mock import patch


class ThemeTokenTests(unittest.TestCase):
    def test_theme_tokens_have_required_keys(self):
        from app import THEME_TOKENS

        required = {
            "bg", "surface", "surface-2", "border", "text", "text-muted", "icon",
            "accent", "accent-soft", "success", "success-soft", "danger", "danger-soft",
            "warning", "warning-soft", "shadow", "sidebar-bg", "btn-primary-text",
        }
        for mode in ("light", "dark"):
            self.assertIn(mode, THEME_TOKENS)
            missing = required - set(THEME_TOKENS[mode].keys())
            self.assertFalse(missing, f"{mode} missing tokens: {sorted(missing)}")

    def test_dark_palette_matches_design(self):
        from app import THEME_TOKENS

        dark = THEME_TOKENS["dark"]
        self.assertEqual(dark["bg"], "#101318")
        self.assertEqual(dark["sidebar-bg"], "#171B23")
        self.assertEqual(dark["surface"], "#1D2430")
        self.assertEqual(dark["text"], "#F5F7FA")
        self.assertEqual(dark["text-muted"], "#AAB3C2")
        self.assertEqual(dark["accent"], "#3985F7")
        self.assertEqual(dark["border"], "#303846")
        self.assertEqual(dark["success"], "#22C55E")
        self.assertEqual(dark["warning"], "#F59E0B")
        self.assertEqual(dark["danger"], "#EF4444")

    def test_light_palette_keeps_brand_identity(self):
        from app import THEME_TOKENS

        light = THEME_TOKENS["light"]
        self.assertEqual(light["bg"], "#F0F2F5")
        self.assertEqual(light["surface"], "#FFFFFF")
        self.assertEqual(light["text"], "#1C1E21")
        self.assertEqual(light["accent"], "#1877F2")
        self.assertEqual(light["sidebar-bg"], "#FFFFFF")


class GetThemeTests(unittest.TestCase):
    def test_defaults_to_light_when_context_missing(self):
        from frontend.state import get_theme

        with patch("frontend.state.st") as mock_st:
            mock_st.context = None
            self.assertEqual(get_theme(), "light")

    def test_respects_explicit_dark(self):
        from frontend.state import get_theme

        with patch("frontend.state.st") as mock_st:
            mock_st.context.theme.type = "dark"
            mock_st.context.theme.base = "light"
            self.assertEqual(get_theme(), "dark")

    def test_respects_explicit_light(self):
        from frontend.state import get_theme

        with patch("frontend.state.st") as mock_st:
            mock_st.context.theme.type = "light"
            mock_st.context.theme.base = "dark"
            self.assertEqual(get_theme(), "light")

    def test_falls_back_to_base(self):
        from frontend.state import get_theme

        with patch("frontend.state.st") as mock_st:
            mock_st.context.theme.type = ""
            mock_st.context.theme.base = "dark"
            self.assertEqual(get_theme(), "dark")


if __name__ == "__main__":
    unittest.main()
