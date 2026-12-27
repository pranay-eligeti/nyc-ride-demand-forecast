"""Smoke test of the dashboard against the committed result files."""
import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # the standard-library demo can run without Streamlit
    AppTest = None

APP = str(Path(__file__).resolve().parent / "app.py")


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class DashboardTests(unittest.TestCase):
    def test_renders_and_reacts(self):
        app = AppTest.from_file(APP, default_timeout=180).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("not Uber demand", app.info[0].value)
        self.assertEqual(len(app.dataframe), 2)
        app.radio[0].set_value("1 h model WAPE")
        app.slider[0].set_value(3)
        app.selectbox[0].select_index(5)
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)


if __name__ == "__main__":
    unittest.main()
