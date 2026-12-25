mod common;

use agentkit_hooks_runner::inbox::{
    post_inbox, sync_inbox, InboxCallTarget, InboxClaim, InboxDelivery, InboxItem,
    InboxTargetInput, PostInboxOptions,
};
use agentkit_hooks_runner::transcript::InboxSlot;
use common::{default_facts, session_dir, temp_dir};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn post(session: &str, text: &str, home: &str, key: Option<&str>) -> Result<String, String> {
    post_inbox(
        &InboxTargetInput::RawOrOpaque(session.to_string()),
        text,
        Some(home),
        &PostInboxOptions {
            idempotency_key: key.map(ToString::to_string),
            ..Default::default()
        },
    )
}

/// Claims every unread message of `session`; `during` runs while the claim is in progress.
fn claim(
    session: &str,
    home: &str,
    mut during: impl FnMut(&[String]),
) -> Result<Option<InboxDelivery>, String> {
    sync_inbox(
        &InboxCallTarget::RawSessionId(session.to_string()),
        &default_facts(),
        Some(InboxClaim {
            slot: InboxSlot::PostTool,
            inline_budget_chars: 100_000,
            render: Box::new(move |items, _| {
                let texts: Vec<String> = items
                    .iter()
                    .map(|item| match item {
                        InboxItem::Inline { text } => text.clone(),
                        InboxItem::File { path, .. } => path.clone(),
                    })
                    .collect();
                during(&texts);
                Some(texts.join("\n"))
            }),
        }),
        Some(home),
        || true,
        |problem| panic!("{problem}"),
    )
}

#[test]
fn a_busy_inbox_does_not_delay_another_inbox() {
    let root = temp_dir("agentkit-inbox-independent");
    let home = root.join("home");
    let home = home.to_str().unwrap();
    post("busy", "first", home, None).unwrap();

    let mut delivery = claim("busy", home, |_| {
        let started = Instant::now();
        post("other", "plain", home, None).unwrap();
        post("other", "keyed", home, Some("k")).unwrap();
        let mut taken = claim("other", home, |texts| {
            assert_eq!(texts, ["plain", "keyed"]);
        })
        .unwrap()
        .unwrap();
        taken.settle(true).unwrap();
        assert!(started.elapsed() < Duration::from_secs(4));
    })
    .unwrap()
    .unwrap();
    delivery.settle(true).unwrap();

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_post_waits_for_a_claim_of_the_same_inbox() {
    let root = temp_dir("agentkit-inbox-same");
    let home = root.join("home");
    let home = home.to_str().unwrap().to_string();
    post("one", "first", &home, None).unwrap();

    let (posted, was_posted) = mpsc::channel();
    let mut delivery = claim("one", &home, |texts| {
        assert_eq!(texts, ["first"]);
        let (posted, home) = (posted.clone(), home.clone());
        std::thread::spawn(move || posted.send(post("one", "second", &home, None)).unwrap());
        assert!(was_posted.recv_timeout(Duration::from_millis(300)).is_err());
    })
    .unwrap()
    .unwrap();
    was_posted
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    delivery.settle(true).unwrap();

    let mut second = claim("one", &home, |texts| assert_eq!(texts, ["second"]))
        .unwrap()
        .unwrap();
    second.settle(true).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn posts_racing_with_removal_of_the_empty_inbox_are_each_taken_once() {
    const POSTERS: usize = 4;
    const POSTS_EACH: usize = 60;
    let root = temp_dir("agentkit-inbox-race");
    let home_path = root.join("home");
    let home = home_path.to_str().unwrap();
    let finished = AtomicUsize::new(0);
    let mut taken: Vec<String> = Vec::new();

    std::thread::scope(|scope| {
        for poster in 0..POSTERS {
            let finished = &finished;
            scope.spawn(move || {
                for index in 0..POSTS_EACH {
                    let text = format!("{poster}-{index}");
                    let key = (index % 5 == 0).then_some(text.as_str());
                    let path = post("race", &text, home, key).unwrap();
                    if key.is_some() {
                        assert_eq!(post("race", &text, home, key).unwrap(), path);
                    }
                }
                finished.fetch_add(1, Ordering::SeqCst);
            });
        }
        loop {
            let all_posted = finished.load(Ordering::SeqCst) == POSTERS;
            let delivery = claim("race", home, |texts| taken.extend_from_slice(texts)).unwrap();
            match delivery {
                Some(mut delivery) => delivery.settle(true).unwrap(),
                None if all_posted => break,
                None => {}
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    });

    assert_eq!(taken.len(), POSTERS * POSTS_EACH);
    assert_eq!(
        taken.iter().collect::<BTreeSet<_>>().len(),
        POSTERS * POSTS_EACH
    );
    assert!(!session_dir(&home_path, "race").exists());
    std::fs::remove_dir_all(&root).unwrap();
}
