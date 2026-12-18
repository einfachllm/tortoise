/// Fast per-slot CPU Suffix Automaton (SAM-Decoding) for lossless speculative drafting.
///
/// Indexes prompt + generated tokens in O(1) amortized time per token and proposes exact
/// continuations from the longest matching earlier suffix in < 0.01 ms (zero GPU weights).
pub struct SuffixAutomaton {
    tokens: Vec<i32>,
    states: Vec<SamState>,
    last: usize,
    max_tokens: usize,
}

#[derive(Clone)]
struct SamState {
    len: usize,
    link: i32,
    /// Earliest (strictly prior when followed via suffix link) ending index in `tokens`.
    end_pos: usize,
    /// Most recent strictly-earlier occurrence ending index (`-1` if none).
    recent_pos: i32,
    /// Small transition table (average out-degree < 1.5, faster & smaller than HashMap).
    next: Vec<(i32, i32)>,
}

impl SamState {
    #[inline]
    fn get(&self, tok: i32) -> Option<i32> {
        for &(k, v) in &self.next {
            if k == tok {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn set(&mut self, tok: i32, to: i32) {
        for entry in &mut self.next {
            if entry.0 == tok {
                entry.1 = to;
                return;
            }
        }
        self.next.push((tok, to));
    }
}

impl SuffixAutomaton {
    pub fn new(max_tokens: usize) -> Self {
        let mut sam = Self {
            tokens: Vec::with_capacity(4096),
            states: Vec::with_capacity(8192),
            last: 0,
            max_tokens,
        };
        sam.reset();
        sam
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: -1,
            end_pos: 0,
            recent_pos: -1,
            next: Vec::new(),
        });
        self.last = 0;
    }

    #[inline]
    pub fn push(&mut self, tok: i32) {
        if self.tokens.len() >= self.max_tokens {
            // Keep the most recent half of the window to bound memory on 256K+ contexts.
            let keep = self.max_tokens / 2;
            let tail: Vec<i32> = self.tokens[self.tokens.len() - keep..].to_vec();
            self.reset();
            for t in tail {
                self.push_inner(t);
            }
        }
        self.push_inner(tok);
    }

    pub fn extend_slice(&mut self, toks: &[i32]) {
        if toks.len() > self.max_tokens {
            let start = toks.len() - self.max_tokens;
            self.reset();
            for &t in &toks[start..] {
                self.push_inner(t);
            }
        } else {
            for &t in toks {
                self.push(t);
            }
        }
    }

    #[inline]
    fn push_inner(&mut self, tok: i32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);

        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: 0,
            end_pos: pos,
            recent_pos: -1,
            next: Vec::new(),
        });

        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].get(tok).is_none() {
            self.states[p as usize].set(tok, cur as i32);
            p = self.states[p as usize].link;
        }

        if p < 0 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].get(tok).unwrap() as usize;
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
                // Record `q`'s previous end_pos as `recent_pos` before updating `end_pos`
                let prev = self.states[q].end_pos as i32;
                self.states[q].recent_pos = prev;
                self.states[q].end_pos = pos;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p as usize].len + 1;
                cloned.recent_pos = cloned.end_pos as i32;
                cloned.end_pos = pos;
                self.states.push(cloned);

                while p >= 0 && self.states[p as usize].get(tok) == Some(q as i32) {
                    self.states[p as usize].set(tok, clone as i32);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
    }

    /// Propose up to `max_draft` continuation tokens if an earlier suffix of length >= `min_match`
    /// exists in the token history. Returns `(match_len, draft_tokens)`.
    pub fn draft(&self, min_match: usize, max_draft: usize) -> Option<(usize, Vec<i32>)> {
        let n = self.tokens.len();
        if n < min_match + 1 {
            return None;
        }
        // Walk suffix links from `self.last` to find the longest suffix that occurred earlier.
        let mut u = self.states[self.last].link;
        while u > 0 {
            let st = &self.states[u as usize];
            if st.len < min_match {
                return None;
            }
            // Prefer most recent strictly-earlier occurrence (`recent_pos`), falling back to `end_pos` if strictly earlier.
            let src_end = if st.recent_pos >= 0 && (st.recent_pos as usize) + 1 < n {
                Some(st.recent_pos as usize)
            } else if st.end_pos + 1 < n {
                Some(st.end_pos)
            } else {
                None
            };
            if let Some(ep) = src_end {
                let start = ep + 1;
                let k = if st.len >= 5 { max_draft } else { max_draft.min(3) };
                let end = (start + k).min(n);
                if end > start {
                    return Some((st.len, self.tokens[start..end].to_vec()));
                }
            }
            u = st.link;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_automaton_proposes_exact_continuation() {
        let mut sam = SuffixAutomaton::new(1024);
        // Feed a sequence with a repeated 5-token phrase followed by [99, 100, 101, 102]
        sam.extend_slice(&[1, 2, 3, 4, 5, 99, 100, 101, 102, 50, 51, 1, 2, 3, 4, 5]);
        let (mlen, draft) = sam.draft(3, 4).expect("should find matching suffix");
        assert_eq!(mlen, 5);
        assert_eq!(draft, vec![99, 100, 101, 102]);
    }

    #[test]
    fn suffix_automaton_returns_none_below_min_match_and_after_reset() {
        let mut sam = SuffixAutomaton::new(1024);
        sam.extend_slice(&[1, 2, 3, 4, 5, 6, 7]);
        assert!(sam.draft(2, 4).is_none());

        sam.extend_slice(&[1, 2, 3]);
        assert!(sam.draft(4, 4).is_none()); // match len is 3 < 4
        let (mlen, draft) = sam.draft(3, 6).expect("match len 3 >= 3");
        assert_eq!(mlen, 3);
        // For match len < 5, draft length is capped at 3
        assert_eq!(draft, vec![4, 5, 6]);

        sam.reset();
        assert!(sam.draft(1, 4).is_none());
    }

    #[test]
    fn suffix_automaton_window_truncation_keeps_recent_history() {
        let mut sam = SuffixAutomaton::new(16);
        for i in 0..24 {
            sam.push(i);
        }
        // Push a repeated tail from the recent half [18, 19, 20]
        sam.extend_slice(&[18, 19, 20]);
        let (mlen, draft) = sam.draft(3, 3).expect("recent suffix should survive window trim");
        assert_eq!(mlen, 3);
        assert_eq!(draft, vec![21, 22, 23]);
    }
}
