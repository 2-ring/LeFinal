// RUA 0.1.11 opens the right format, but AVFoundation resets its interval as
// capture starts. Apply it in the owning process, also on camera retries.
#import <AVFoundation/AVFoundation.h>

static BOOL configureWrist(AVCaptureDevice *device, int fps) {
    if (fabs(1.0 / CMTimeGetSeconds(device.activeVideoMinFrameDuration) - fps) < 0.01 &&
        fabs(1.0 / CMTimeGetSeconds(device.activeVideoMaxFrameDuration) - fps) < 0.01) return YES;
    NSError *error = nil;
    if (![device lockForConfiguration:&error]) {
        NSLog(@"Wrist camera configuration failed: %@", error);
        return NO;
    }
    @try {
        for (AVFrameRateRange *range in device.activeFormat.videoSupportedFrameRateRanges) {
            // UVC advertises 15.000015 fps. Use the exact advertised duration.
            if (fabs(range.maxFrameRate - fps) > 0.01) continue;
            device.activeVideoMinFrameDuration = range.minFrameDuration;
            device.activeVideoMaxFrameDuration = range.minFrameDuration;
            NSLog(@"Wrist camera %@ configured at %.2f FPS", device.uniqueID,
                  1.0 / CMTimeGetSeconds(device.activeVideoMinFrameDuration));
            return YES;
        }
        NSLog(@"Wrist camera %@ does not support %d FPS", device.uniqueID, fps);
    } @catch (NSException *exception) {
        NSLog(@"Wrist camera frame rate failed: %@", exception.reason);
    } @finally {
        [device unlockForConfiguration];
    }
    return NO;
}

__attribute__((constructor))
static void observeCapture(void) {
    @autoreleasepool {
        NSDictionary *env = NSProcessInfo.processInfo.environment;
        NSString *uid = env[@"LEFINAL_WRIST_UID"];
        int fps = [env[@"LEFINAL_WRIST_FPS"] intValue];
        if (!uid.length || fps <= 0) return;
        NSArray *args = NSProcessInfo.processInfo.arguments;
        if (args.count < 4 || ![args[1] isEqual:@"__capture"] ||
            ![args[2] isEqual:@"wrist"] || ![args[3] isEqual:uid]) return;

        // This command-line worker doesn't pump the main run loop for capture
        // notifications. Check after open and on session resets, off the frame thread.
        static dispatch_source_t timer;
        timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                       dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC),
                                  2 * NSEC_PER_SEC, 100 * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(timer, ^{
            @autoreleasepool {
                AVCaptureDevice *device = [AVCaptureDevice deviceWithUniqueID:uid];
                if (device && !configureWrist(device, fps)) dispatch_source_cancel(timer);
            }
        });
        dispatch_resume(timer);
    }
}
