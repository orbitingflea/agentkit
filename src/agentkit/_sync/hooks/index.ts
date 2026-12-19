import type {
  CheckHooks as CheckHooksFn,
  DrainInbox as DrainInboxFn,
  PostInbox as PostInboxFn,
  ResumeSession as ResumeSessionFn,
  RunHooks as RunHooksFn,
  SetupHooks as SetupHooksFn,
  TeardownHooks as TeardownHooksFn,
} from "../abstract/hooks.ts";
import { drainInbox, postInbox, resumeSession, runHooks } from "./bridge.ts";
import { checkHooks, setupHooks, teardownHooks } from "./installer.ts";

export const SetupHooks: SetupHooksFn = setupHooks;

export const TeardownHooks: TeardownHooksFn = teardownHooks;

export const CheckHooks: CheckHooksFn = checkHooks;

export const RunHooks: RunHooksFn = runHooks;

export const PostInbox: PostInboxFn = postInbox;

export const DrainInbox: DrainInboxFn = drainInbox;

export const ResumeSession: ResumeSessionFn = resumeSession;
