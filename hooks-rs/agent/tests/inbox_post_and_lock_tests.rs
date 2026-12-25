mod common;

use agentkit_hooks_runner::inbox::{
    inbox_deadline, post_inbox, stamp, sync_inbox, Deadline, InboxCallTarget, InboxTargetInput,
    PostInboxOptions, DEFAULT_INBOX_DEADLINE_MS, MAX_INBOX_SESSION_ID_BYTES, MAX_INBOX_TEXT_BYTES,
};
use agentkit_hooks_runner::shapes::epoch_ms;
use agentkit_hooks_runner::transcript::InboxSlot;
use common::{
    claim_for, default_facts, inbox_root, mode_bits, posted_ms, session_dir, take_unread, temp_dir,
    SESSION,
};
use std::ffi::CString;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

#[test]
fn post_deadlines_ordering_validation_and_symlinks() {
    let root = temp_dir("agentkit-inbox-core");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

    let first = post_inbox(
        &target,
        "first",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let second = post_inbox(
        &target,
        "second",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();

    let sdir = session_dir(&home, SESSION);
    assert_eq!(Path::new(&first).parent().unwrap(), sdir);
    assert_eq!(mode_bits(Path::new(&first)), 0o600);
    assert_eq!(mode_bits(Path::new(&second)), 0o600);
    assert_eq!(mode_bits(&sdir), 0o700);
    assert_eq!(mode_bits(&inbox_root(&home)), 0o700);

    assert_eq!(take_unread(&target, home_str), vec!["first", "second"]);
    assert_eq!(take_unread(&target, home_str), Vec::<String>::new());
    assert!(!sdir.exists());

    // Path traversal id stays inside hashed dir.
    let sneaky = InboxTargetInput::RawOrOpaque("../../../etc/passwd".to_string());
    let sp = post_inbox(&sneaky, "hi", Some(home_str), &PostInboxOptions::default()).unwrap();
    assert_eq!(
        Path::new(&sp).parent().unwrap(),
        session_dir(&home, "../../../etc/passwd")
    );
    assert_eq!(take_unread(&sneaky, home_str), vec!["hi"]);

    // Validation rejections
    for bad in [
        "",
        "   ",
        "has:colon",
        "bad\0id",
        &"é".repeat(MAX_INBOX_SESSION_ID_BYTES / 2 + 1),
    ] {
        let t = InboxTargetInput::RawOrOpaque(bad.to_string());
        assert!(post_inbox(&t, "hi", Some(home_str), &PostInboxOptions::default()).is_err());
    }
    assert!(post_inbox(
        &target,
        " \n ",
        Some(home_str),
        &PostInboxOptions::default()
    )
    .is_err());
    assert!(post_inbox(
        &target,
        &"é".repeat(MAX_INBOX_TEXT_BYTES / 2 + 1),
        Some(home_str),
        &PostInboxOptions::default()
    )
    .is_err());

    // Deadlines
    let by_default =
        post_inbox(&target, "d", Some(home_str), &PostInboxOptions::default()).unwrap();
    let after = post_inbox(
        &target,
        "a",
        Some(home_str),
        &PostInboxOptions {
            deadline: Some(Deadline::AfterMs(1500.0)),
            ..Default::default()
        },
    )
    .unwrap();
    let at = post_inbox(
        &target,
        "at",
        Some(home_str),
        &PostInboxOptions {
            deadline: Some(Deadline::AtMs(1_900_000_000_000.4)),
            ..Default::default()
        },
    )
    .unwrap();
    let never = post_inbox(
        &target,
        "n",
        Some(home_str),
        &PostInboxOptions {
            deadline: Some(Deadline::Never),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        inbox_deadline(&by_default).unwrap() - posted_ms(&by_default),
        DEFAULT_INBOX_DEADLINE_MS
    );
    assert_eq!(inbox_deadline(&after).unwrap() - posted_ms(&after), 1500);
    assert_eq!(inbox_deadline(&at), Some(1_900_000_000_000));
    assert_eq!(inbox_deadline(&never), None);
    assert!(never.ends_with("-none-none.msg"));
    assert_eq!(
        inbox_deadline(&format!("/x/{}-000001-0123456789ab.msg", stamp(5000))),
        Some(65_000)
    );

    for bad_opts in [
        PostInboxOptions {
            deadline: Some(Deadline::AfterMs(-1.0)),
            ..Default::default()
        },
        PostInboxOptions {
            deadline: Some(Deadline::AfterMs(f64::NAN)),
            ..Default::default()
        },
        PostInboxOptions {
            deadline: Some(Deadline::AtMs(f64::INFINITY)),
            ..Default::default()
        },
        PostInboxOptions {
            deadline: Some(Deadline::AtMs(-1.0)),
            ..Default::default()
        },
    ] {
        assert!(post_inbox(&target, "bad", Some(home_str), &bad_opts).is_err());
    }
    assert_eq!(take_unread(&target, home_str), vec!["d", "a", "at", "n"]);

    // Future clock & MAX_SEQUENCE rollover
    post_inbox(
        &target,
        "first",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let ahead_ms = epoch_ms() + 3_600_000;
    let ahead = stamp(ahead_ms);
    fs::write(
        sdir.join(format!("{ahead}-000007-ffffffffffff-none.msg")),
        "second",
    )
    .unwrap();
    fs::write(
        sdir.join(format!("{ahead}-999999-ffffffffffff.msg")),
        "third",
    )
    .unwrap();
    let fourth = post_inbox(
        &target,
        "fourth",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    assert!(Path::new(&fourth)
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with(&format!("{}-000000", stamp(ahead_ms + 1))));
    assert_eq!(
        take_unread(&target, home_str),
        vec!["first", "second", "third", "fourth"]
    );

    // Symlinked inbox folder refused before listing.
    let link_home = root.join("link-home");
    let external = root.join("external");
    fs::create_dir_all(&external).unwrap();
    fs::create_dir_all(link_home.join(".agentkit/state")).unwrap();
    symlink(&external, inbox_root(&link_home)).unwrap();
    let err = post_inbox(
        &target,
        "hi",
        Some(link_home.to_str().unwrap()),
        &PostInboxOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("a link"), "expected link error, got {err}");

    // Symlink .msg entry dropped without following.
    post_inbox(
        &target,
        "real",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let secret = root.join("secret.txt");
    fs::write(&secret, "secret").unwrap();
    symlink(
        &secret,
        sdir.join(format!("{}-000000-000000000000.msg", stamp(0))),
    )
    .unwrap();
    let mut delivery = sync_inbox(
        &InboxCallTarget::Standard(target.clone()),
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    assert!(delivery.text.ends_with("]\nreal"));
    delivery.settle(true).unwrap();
    assert_eq!(fs::read_to_string(&secret).unwrap(), "secret");
    assert!(!sdir.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn keyed_posts_keep_their_keys_in_a_private_regular_file() {
    let root = temp_dir("agentkit-inbox-keys");
    let post = |home: &Path, key: Option<&str>| {
        post_inbox(
            &InboxTargetInput::RawOrOpaque(SESSION.to_string()),
            "text",
            home.to_str(),
            &PostInboxOptions {
                idempotency_key: key.map(ToString::to_string),
                ..Default::default()
            },
        )
    };

    let home = root.join("home");
    let first = post(&home, Some("k")).unwrap();
    assert_eq!(
        mode_bits(&home.join(".agentkit/state/inbox-keys.sqlite")),
        0o600
    );
    fs::remove_file(&first).unwrap();
    assert_eq!(post(&home, Some("k")).unwrap(), first);
    assert!(!session_dir(&home, SESSION).exists());

    let outside = root.join("outside.db");
    fs::write(&outside, "").unwrap();
    let refuses_keys_in = |name: &str, place: &dyn Fn(&Path)| {
        let home = root.join(name);
        post(&home, None).unwrap();
        place(&home.join(".agentkit/state/inbox-keys.sqlite"));
        assert!(post(&home, Some("k")).is_err(), "{name}");
        post(&home, None).unwrap();
    };
    refuses_keys_in("link", &|file| symlink(&outside, file).unwrap());
    refuses_keys_in("folder", &|file| fs::create_dir(file).unwrap());
    refuses_keys_in("fifo", &|file| {
        let file = CString::new(file.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(file.as_ptr(), 0o600) }, 0);
    });
    assert_eq!(fs::read(&outside).unwrap(), b"");

    let _ = fs::remove_dir_all(&root);
}
