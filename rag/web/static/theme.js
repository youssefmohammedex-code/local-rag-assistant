// Runs before the page is drawn, so a chosen theme doesn't flash in the other one first.
try {
  const theme = localStorage.getItem("theme");
  if (theme) document.documentElement.dataset.theme = theme;
} catch { /* storage is turned off: the computer's theme is used */ }
