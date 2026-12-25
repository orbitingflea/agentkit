import type {
  CheckHooks as CheckHooksFn,
  SetupHooks as SetupHooksFn,
  TeardownHooks as TeardownHooksFn,
} from "../abstract/hooks.ts";
import { checkHooks, setupHooks, teardownHooks } from "./installer.ts";

export const SetupHooks: SetupHooksFn = setupHooks;

export const TeardownHooks: TeardownHooksFn = teardownHooks;

export const CheckHooks: CheckHooksFn = checkHooks;
