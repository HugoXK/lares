/* Runs before the stylesheet paints, so a stored night theme never flashes a
   light page. app.js owns the toggle; this module only resolves the first
   value from the stored choice or the system. */
(function () {
  var KEY = "lares.theme";
  var root = document.documentElement;
  var stored = null;
  try {
    stored = localStorage.getItem(KEY);
  } catch (error) {
    stored = null;
  }
  var system =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  var theme = stored === "light" || stored === "dark" ? stored : system;
  root.dataset.theme = theme;
  root.style.colorScheme = theme;
})();
