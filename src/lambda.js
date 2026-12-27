import { compose } from "./crop.js";
// Direct invocation with a saved detection event. No runtime SDK required.
export async function handler(event) {
  return compose(event);
}
