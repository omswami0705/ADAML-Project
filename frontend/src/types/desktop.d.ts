/** Types the restricted Electron preload surface consumed by the React shell. */
interface Window {
  adaml?: {
    health(): Promise<boolean>;
    socketUrl(): Promise<string>;
  };
}
