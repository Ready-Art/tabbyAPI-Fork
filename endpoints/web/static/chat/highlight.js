// Assistant Chat — lightweight syntax highlighting for fenced code blocks.
// Escape-first regex tokenizer: raw code is matched by ordered rules
// (comments/strings first), every emitted piece is HTML-escaped, matched
// tokens are wrapped in <span class="tok-…">. No raw HTML path exists.
// CSP-safe: no external libraries, no eval.

const KW = {
  python: "def class return if elif else for while break continue pass import from as with try except finally raise yield lambda global nonlocal assert del in is not and or None True False async await match case self",
  javascript: "const let var function return if else for while do break continue switch case default new delete typeof instanceof in of class extends super this import export from as async await yield try catch finally throw static get set null undefined true false void",
  typescript: "const let var function return if else for while do break continue switch case default new delete typeof instanceof in of class extends super this import export from as async await yield try catch finally throw static get set null undefined true false void interface type enum implements readonly public private protected abstract declare namespace keyof infer satisfies",
  c: "auto break case char const continue default do double else enum extern float for goto if int long register return short signed sizeof static struct switch typedef union unsigned void volatile while inline restrict",
  cpp: "alignas alignof auto bool break case catch char class const constexpr continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept nullptr operator private protected public register return short signed sizeof static static_cast struct switch template this throw true try typedef typename union unsigned using virtual void volatile while",
  csharp: "abstract as base bool break byte case catch char checked class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using virtual void volatile while async await var record",
  rust: "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while union",
  go: "break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var nil true false iota append cap close copy delete len make new panic print println recover",
  java: "abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for goto if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while true false null var record sealed permits yield",
  kotlin: "as break class continue do else false for fun if in interface is null object package return super this throw true try typealias typeof val var when while by catch constructor delegate dynamic field file finally get import init param property receiver set setparam where actual abstract annotation companion const crossinline data enum expect external final infix inline inner internal lateinit noinline open operator out override private protected public reified sealed suspend tailrec vararg",
  swift: "associatedtype class deinit enum extension fileprivate func import init inout internal let open operator private protocol public rethrows static struct subscript typealias var break case continue default defer do else fallthrough for guard if in repeat return switch where while as catch false is nil throw throws true try",
  ruby: "def end class module if elsif else unless while until for do begin rescue ensure raise return yield break next redo retry case when then in and or not alias defined? super self nil true false require require_relative attr_accessor attr_reader attr_writer lambda proc",
  php: "abstract and array as break callable case catch class clone const continue declare default do echo else elseif empty enddeclare endfor endforeach endif endswitch endwhile enum extends final finally fn for foreach function global goto if implements include include_once instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while xor yield true false null",
  sql: "select from where insert into values update set delete create table alter drop index view join inner left right full outer on as and or not null is in between like exists union all distinct order by group having limit offset count sum avg min max case when then else end primary key foreign references constraint default check unique cascade truncate begin commit rollback transaction grant revoke with returning",
  bash: "if then else elif fi for while until do done case esac function select in time coproc break continue return exit local export readonly declare typeset shift eval exec set unset source alias trap wait echo printf read cd pwd test true false",
  yaml: "true false null yes no on off",
  json: "true false null",
};

// Fence info strings → rule set.
const ALIAS = {
  js: "javascript", jsx: "javascript", mjs: "javascript", cjs: "javascript",
  ts: "typescript", tsx: "typescript",
  py: "python", python3: "python",
  "c++": "cpp", cc: "cpp", h: "cpp", hpp: "cpp", cxx: "cpp",
  cs: "csharp", "c#": "csharp",
  rs: "rust", golang: "go",
  sh: "bash", shell: "bash", zsh: "bash", console: "bash", shellsession: "bash",
  yml: "yaml", md: "markdown",
  html: "markup", xml: "markup", svg: "markup", vue: "markup",
  scss: "css", less: "css",
  plaintext: "plain", text: "plain", txt: "plain", "": "plain",
  kt: "kotlin", kts: "kotlin", rb: "ruby",
};

function kwSet(lang) {
  return new Set((KW[lang] || "").split(/\s+/).filter(Boolean));
}

function rulesFor(lang) {
  const kw = kwSet(lang);
  const rules = [];
  const hashComment = ["python", "ruby", "bash", "yaml"].includes(lang);
  const slashComment = ["javascript", "typescript", "c", "cpp", "csharp", "rust", "go", "java", "kotlin", "swift", "php"].includes(lang);

  if (lang === "markup") {
    rules.push({ cls: "com", re: /<!--[\s\S]*?-->/g });
    rules.push({ cls: "str", re: /"[^"]*"|'[^']*'/g });
    rules.push({ cls: "kw", re: /<\/?[a-zA-Z][\w:-]*|\/?>/g });
    return rules;
  }
  if (lang === "css") {
    rules.push({ cls: "com", re: /\/\*[\s\S]*?\*\//g });
    rules.push({ cls: "str", re: /"[^"]*"|'[^']*'/g });
    rules.push({ cls: "kw", re: /@[\w-]+|!important/g });
    rules.push({ cls: "num", re: /#[0-9a-fA-F]{3,8}\b|\b\d+(?:\.\d+)?(?:px|em|rem|%|vh|vw|s|ms|deg|fr)?\b/g });
    rules.push({ cls: "fn", re: /[a-zA-Z-]+(?=\s*\()/g });
    rules.push({ cls: "type", re: /[.#][a-zA-Z_][\w-]*|::?[a-zA-Z-]+(?=\s*\{)/g });
    return rules;
  }
  if (hashComment) rules.push({ cls: "com", re: /#[^\n]*/g });
  if (slashComment) rules.push({ cls: "com", re: /\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\n]*/g });
  if (lang === "sql") rules.push({ cls: "com", re: /--[^\n]*|\/\*[\s\S]*?(?:\*\/|$)/g });
  if (lang === "python") {
    rules.push({ cls: "str", re: /"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*(?:"|$)|'(?:\\.|[^'\\\n])*(?:'|$)/g });
  } else if (lang === "javascript" || lang === "typescript") {
    rules.push({ cls: "str", re: /`(?:\\.|[^`\\])*(?:`|$)|"(?:\\.|[^"\\\n])*(?:"|$)|'(?:\\.|[^'\\\n])*(?:'|$)/g });
  } else if (lang === "json") {
    rules.push({ cls: "str", re: /"(?:\\.|[^"\\])*(?:"|$)/g });
  } else {
    rules.push({ cls: "str", re: /"(?:\\.|[^"\\\n])*(?:"|$)|'(?:\\.|[^'\\\n])*(?:'|$)/g });
  }
  if (lang === "bash") {
    rules.push({ cls: "type", re: /\$\{[^}]*\}|\$[A-Za-z_]\w*|\$[0-9@#?!\-$]/g });
  }
  rules.push({ cls: "num", re: /\b(?:0[xXbBoO][0-9a-fA-F_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)[a-zA-Z_]*\b/g });
  if (kw.size) {
    rules.push({
      cls: "kw",
      re: /[A-Za-z_]\w*[!?]?/g,
      test: (word) => kw.has(lang === "sql" ? word.toLowerCase() : word),
    });
  }
  rules.push({ cls: "fn", re: /[A-Za-z_]\w*(?=\s*\()/g });
  rules.push({ cls: "type", re: /\b[A-Z][A-Za-z0-9_]*\b/g });
  return rules;
}

const ESC_MAP = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ESC_MAP[c]);
}

export function resolveLang(info) {
  const l = String(info || "").trim().toLowerCase().split(/\s+/)[0];
  if (ALIAS[l] !== undefined) return ALIAS[l];
  return KW[l] !== undefined || ["markup", "css", "plain", "markdown"].includes(l) ? l : "plain";
}

// Highlight raw code → safe HTML. Each iteration runs every rule once from
// the cursor (native regex scan); the earliest match wins, rule order breaks
// ties. Unmatched runs are escaped verbatim. Unknown languages → plain text.
export function highlight(code, lang) {
  const resolved = resolveLang(lang);
  if (resolved === "plain" || resolved === "markdown") return esc(code);
  const rules = rulesFor(resolved);
  let out = "";
  let pos = 0;
  const n = code.length;
  while (pos < n) {
    // First ACCEPTED match per rule (keyword rules skip non-keyword words).
    const candidates = [];
    for (const rule of rules) {
      rule.re.lastIndex = pos;
      let m = rule.re.exec(code);
      if (!m || m[0].length === 0) continue;
      if (rule.test) {
        while (m && !rule.test(m[0])) m = rule.re.exec(code);
      }
      if (m && m[0].length > 0) candidates.push({ rule, m });
    }
    if (!candidates.length) {
      out += esc(code.slice(pos));
      break;
    }
    const atPos = candidates.filter((c) => c.m.index === pos);
    if (atPos.length) {
      const { rule, m } = atPos[0]; // rule order = priority (comments/strings first)
      out += `<span class="tok-${rule.cls}">${esc(m[0])}</span>`;
      pos += m[0].length;
    } else {
      let next = n;
      for (const c of candidates) if (c.m.index < next) next = c.m.index;
      out += esc(code.slice(pos, next));
      pos = next;
    }
  }
  return out;
}