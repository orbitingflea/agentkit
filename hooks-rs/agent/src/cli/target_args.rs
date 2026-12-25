use crate::inbox::InboxTargetInput;
use agentkit_hook_common::t3::js_trim;

#[derive(Debug, Default)]
pub(super) struct TargetArgs {
    t3_thread_id: Option<String>,
    t3_base_dir: Option<String>,
    opaque_target: Option<String>,
}

pub(super) fn consume_opt_str(
    slot: &mut Option<String>,
    flag: &str,
    args: &[String],
    at: &mut usize,
) -> Result<bool, ()> {
    let word = args[*at].as_str();
    if let Some(rest) = word.strip_prefix(flag) {
        if let Some(val) = rest.strip_prefix('=') {
            if slot.is_some() {
                return Err(());
            }
            *slot = Some(val.to_string());
            *at += 1;
            return Ok(true);
        }
        if rest.is_empty() {
            *at += 1;
            let val = args.get(*at).map(String::as_str).unwrap_or("");
            if js_trim(val).is_empty() || slot.is_some() {
                return Err(());
            }
            *slot = Some(val.to_string());
            *at += 1;
            return Ok(true);
        }
    }
    Ok(false)
}

impl TargetArgs {
    pub(super) fn try_consume(&mut self, args: &[String], at: &mut usize) -> Result<bool, ()> {
        Ok(
            consume_opt_str(&mut self.t3_thread_id, "--t3-thread", args, at)?
                || consume_opt_str(&mut self.t3_base_dir, "--t3-base-dir", args, at)?
                || consume_opt_str(&mut self.opaque_target, "--target", args, at)?,
        )
    }

    pub(super) fn validate(&self) -> bool {
        if self.t3_base_dir.is_some() && self.t3_thread_id.is_none() {
            return false;
        }
        if self.t3_thread_id.is_some() && self.opaque_target.is_some() {
            return false;
        }
        true
    }

    pub(super) fn resolve_with_text(
        self,
        words: &[String],
        positional_is_opaque: bool,
    ) -> Option<(InboxTargetInput, Option<&str>)> {
        if let Some(tid) = self.t3_thread_id {
            if words.len() > 1 {
                return None;
            }
            Some((
                InboxTargetInput::T3 {
                    thread_id: tid,
                    base_dir: self.t3_base_dir,
                },
                words.first().map(String::as_str),
            ))
        } else if let Some(tok) = self.opaque_target {
            if words.len() > 1 {
                return None;
            }
            Some((
                InboxTargetInput::Opaque(tok),
                words.first().map(String::as_str),
            ))
        } else {
            let first = words.first()?;
            if words.len() > 2 {
                return None;
            }
            let target = if positional_is_opaque {
                InboxTargetInput::Opaque(first.clone())
            } else {
                InboxTargetInput::RawOrOpaque(first.clone())
            };
            Some((target, words.get(1).map(String::as_str)))
        }
    }
}
