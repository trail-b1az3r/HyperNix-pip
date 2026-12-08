.pragma library
// HyperNix Lab's palette: black, greys and white. Dark only, no colour accents.

var bg = "#0a0a0a";          // the window
var sidebar = "#0e0e0e";
var panel = "#121212";       // cards, lists
var raised = "#181818";      // fields, inputs
var hover = "#202020";
var selected = "#262626";
var border = "#242424";
var borderStrong = "#363636";
var text = "#ececec";
var textDim = "#a3a3a3";
var textFaint = "#6e6e6e";
var white = "#ffffff";
var black = "#000000";
var userBubble = "#1c1c1c";

var radius = 6;
var gap = 12;
var fontSmall = 11;
var fontBody = 13;
var fontLarge = 15;
var fontTitle = 20;
var mono = "DejaVu Sans Mono";

function bytes(n) {
    if (!n) return "0 B";
    var u = ["B", "KB", "MB", "GB", "TB"], i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i === 0 ? n : n.toFixed(n < 10 ? 2 : 1)) + " " + u[i];
}

function count(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(1) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return "" + n;
}

function fitLabel(fit) {
    return { "gpu": "Full GPU offload", "partial": "Partial GPU offload", "cpu": "Runs on CPU",
             "too-large": "Likely too large" }[fit] || fit;
}

function ago(ms) {
    var s = Math.max(0, (Date.now() - ms) / 1000);
    if (s < 60) return "just now";
    if (s < 3600) return Math.floor(s / 60) + " min ago";
    if (s < 86400) return Math.floor(s / 3600) + " h ago";
    return Math.floor(s / 86400) + " d ago";
}
