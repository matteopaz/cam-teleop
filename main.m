#import <UIKit/UIKit.h>
#import <AVFoundation/AVFoundation.h>
#import <simd/simd.h>
#import <CoreMotion/CoreMotion.h>
#import "Pitch.h"
#import <sys/utsname.h>
#import <netinet/in.h>
#import <unistd.h>
#import <fcntl.h>
#import "StereoH264.h"
#import "StereoPreencoder.h"

static NSArray *rows(const vector_float3 *columns, int n) {
    NSMutableArray *matrix = [NSMutableArray new];
    for (int r=0;r<3;r++) {
        NSMutableArray *row = [NSMutableArray new];
        for (int c=0;c<n;c++) [row addObject:@(columns[c][r])];
        [matrix addObject:row];
    }
    return matrix;
}
static BOOL writeAll(int fd,const void *bytes,size_t len) {
    while (len) {
        ssize_t n=send(fd,bytes,len,0);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return NO;
        bytes=(const char *)bytes+n; len-=n;
    }
    return YES;
}
@interface App : UIResponder <UIApplicationDelegate,AVCaptureDataOutputSynchronizerDelegate,AVCaptureVideoDataOutputSampleBufferDelegate>
- (void)showInWindow:(UIWindow *)window;
@end
@interface SceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end
@implementation SceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)sceneSession options:(UISceneConnectionOptions *)options {
    self.window=[[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    [(App *)UIApplication.sharedApplication.delegate showInWindow:self.window];
}
@end
@implementation App {
    UILabel *label;
    AVCaptureMultiCamSession *session;
    AVCaptureDataOutputSynchronizer *sync;
    NSArray<AVCaptureVideoDataOutput *> *outputs;
    NSDictionary *geometry;
    NSMutableArray *sampleQueues[2];
    CMMotionManager *motion;
    NSOperationQueue *motionQueue;
    NSMutableArray<CMDeviceMotion *> *motionHistory;
    dispatch_queue_t capture,network;
    dispatch_source_t listener;
    int client;
    BOOL rawMode, sentPair;
    unsigned pending;
    StereoPreencoder *early;
    BOOL repairingSync;
    unsigned mismatchedPairs;
    double lastSyncRepair;
    uint64_t lastEarlySerial[2]; // Serial network queue only.
    VTCompressionSessionRef encoders[2];
    NSUInteger encoderConnection; // Accessed on the serial network queue.
    CFTimeInterval lastCaptureStatus;
    NSUInteger sequence, connectionID;
}
- (void)status:(NSString *)message {
    dispatch_async(dispatch_get_main_queue(), ^{ self->label.text=message; });
}
- (UISceneConfiguration *)application:(UIApplication *)application configurationForConnectingSceneSession:(UISceneSession *)sceneSession options:(UISceneConnectionOptions *)options {
    UISceneConfiguration *config=[[UISceneConfiguration alloc] initWithName:nil sessionRole:sceneSession.role];
    config.delegateClass=SceneDelegate.class;
    return config;
}
- (void)showInWindow:(UIWindow *)window {
    UIViewController *vc=[UIViewController new];
    if (!label) label=[[UILabel alloc] initWithFrame:vc.view.bounds];
    label.autoresizingMask=UIViewAutoresizingFlexibleWidth|UIViewAutoresizingFlexibleHeight;
    label.textAlignment=NSTextAlignmentCenter; label.numberOfLines=0;
    vc.view.backgroundColor=UIColor.systemBackgroundColor;
    [vc.view addSubview:label]; window.rootViewController=vc; [window makeKeyAndVisible];
    if (capture) return;
    UIApplication.sharedApplication.idleTimerDisabled=YES; client=-1;
    capture=dispatch_queue_create("capture",0); network=dispatch_queue_create("send",0);
    [self status:@"Waiting for camera permission"];
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL ok){
        dispatch_async(self->capture, ^{
            if (!ok) { [self status:@"Allow camera access in Settings"]; return; }
            [self setup];
        });
    }];
}
- (BOOL)configure:(AVCaptureDevice *)rig lenses:(NSArray<AVCaptureDevice *> *)devices
           format:(AVCaptureDeviceFormat *)format duration:(CMTime)duration {
    AVCaptureMultiCamSession *s=[AVCaptureMultiCamSession new];
    NSMutableArray *os=[NSMutableArray new];
    if (![rig lockForConfiguration:nil]) return NO;
    rig.activeFormat=format;
    rig.activeVideoMinFrameDuration=rig.activeVideoMaxFrameDuration=duration;
    if (rig.geometricDistortionCorrectionSupported) rig.geometricDistortionCorrectionEnabled=NO;
    [rig unlockForConfiguration];
    AVCaptureDeviceInput *input=[AVCaptureDeviceInput deviceInputWithDevice:rig error:nil];
    if (!input || ![s canAddInput:input]) return NO;
    input.videoMinFrameDurationOverride=duration;
    [s addInputWithNoConnections:input];
    for (AVCaptureDevice *d in devices) {
        AVCaptureVideoDataOutput *out=[AVCaptureVideoDataOutput new];
        out.alwaysDiscardsLateVideoFrames=YES;
        out.automaticallyConfiguresOutputBufferDimensions=NO;
        out.deliversPreviewSizedOutputBuffers=NO;
        if (![s canAddOutput:out]) return NO;
        [s addOutputWithNoConnections:out];
        NSArray *ports=[input portsWithMediaType:AVMediaTypeVideo sourceDeviceType:d.deviceType sourceDevicePosition:d.position];
        if (!ports.count) return NO;
        AVCaptureConnection *c=[AVCaptureConnection connectionWithInputPorts:@[ports.firstObject] output:out];
        if (![s canAddConnection:c]) return NO;
        [s addConnection:c];
        NSArray *pixelTypes=out.availableVideoCVPixelFormatTypes;
        NSNumber *nv12=@(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        if (![pixelTypes containsObject:nv12]) nv12=@(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
        if (![pixelTypes containsObject:nv12]) return NO;
        out.videoSettings=@{(id)kCVPixelBufferPixelFormatTypeKey:nv12};
        if ([format isVideoStabilizationModeSupported:AVCaptureVideoStabilizationModeStandard]) c.preferredVideoStabilizationMode=AVCaptureVideoStabilizationModeOff;
        if (!c.cameraIntrinsicMatrixDeliverySupported) return NO;
        c.cameraIntrinsicMatrixDeliveryEnabled=YES;
        [os addObject:out];
    }
    if (s.hardwareCost>1) return NO;
    session=s; outputs=os;
    return YES;
}
- (void)setup {
    NSArray<NSString *> *arguments=NSProcessInfo.processInfo.arguments;
    rawMode=[arguments containsObject:@"--raw"];
    BOOL fastest=[arguments containsObject:@"--max-fps"];
    NSInteger width=rawMode ? 0 : 1920;
    NSUInteger widthFlag=[arguments indexOfObject:@"--capture-width"];
    if (widthFlag!=NSNotFound) {
        width=widthFlag+1<arguments.count ? arguments[widthFlag+1].integerValue : 0;
        if (width<=0) { [self status:@"Choose a positive capture width"]; return; }
    }
    NSArray *types=@[AVCaptureDeviceTypeBuiltInDualWideCamera, AVCaptureDeviceTypeBuiltInDualCamera, AVCaptureDeviceTypeBuiltInTripleCamera];
    NSMutableArray *modes=[NSMutableArray new];
    for (NSString *secondary in @[AVCaptureDeviceTypeBuiltInUltraWideCamera, AVCaptureDeviceTypeBuiltInTelephotoCamera]) {
        for (NSString *type in types) {
            AVCaptureDevice *rig=[AVCaptureDevice defaultDeviceWithDeviceType:type mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionBack];
            AVCaptureDevice *a=nil,*b=nil;
            for (AVCaptureDevice *d in rig.constituentDevices) {
                if ([d.deviceType isEqual:AVCaptureDeviceTypeBuiltInWideAngleCamera]) a=d;
                if ([d.deviceType isEqual:secondary]) b=d;
            }
            if (!a || !b) continue;
            NSData *e=[AVCaptureDevice extrinsicMatrixFromDevice:a toDevice:b];
            if (e.length!=sizeof(matrix_float4x3)) continue;
            for (AVCaptureDeviceFormat *format in rig.formats) {
                if (!format.multiCamSupported) continue;
                CMVideoDimensions size=CMVideoFormatDescriptionGetDimensions(format.formatDescription);
                if (width && size.width!=width) continue;
                if (!rawMode && widthFlag==NSNotFound && size.height!=1080) continue;
                for (AVFrameRateRange *range in format.videoSupportedFrameRateRanges) {
                    // The hardware budget may admit a lower rate at the same resolution.
                    NSMutableArray<NSValue *> *durations=[NSMutableArray arrayWithObject:[NSValue valueWithCMTime:range.minFrameDuration]];
                    for (int hz=(int)ceil(range.maxFrameRate)-1; hz>=ceil(range.minFrameRate); hz--)
                        [durations addObject:[NSValue valueWithCMTime:CMTimeMake(1,hz)]];
                    if (CMTimeCompare(durations.lastObject.CMTimeValue,range.maxFrameDuration)!=0)
                        [durations addObject:[NSValue valueWithCMTime:range.maxFrameDuration]];
                    for (NSValue *value in durations) {
                        if (!rawMode && !fastest && 1/CMTimeGetSeconds(value.CMTimeValue)>60.001) continue;
                        [modes addObject:@{@"pixels":@((int64_t)size.width*size.height),
                            @"fps":@(1/CMTimeGetSeconds(value.CMTimeValue)), @"duration":value,
                            @"rig":rig, @"lenses":@[a,b], @"format":format, @"extrinsics":e}];
                    }
                }
            }
        }
    }
    NSString *primary=fastest ? @"fps" : @"pixels";
    NSString *secondary=fastest ? @"pixels" : @"fps";
    [modes sortWithOptions:NSSortStable usingComparator:^NSComparisonResult(NSDictionary *left, NSDictionary *right) {
        NSComparisonResult order=[right[primary] compare:left[primary]];
        return order==NSOrderedSame ? [right[secondary] compare:left[secondary]] : order;
    }];
    for (NSDictionary *mode in modes) {
        AVCaptureDevice *rig=mode[@"rig"];
        NSArray<AVCaptureDevice *> *lenses=mode[@"lenses"];
        if (![self configure:rig lenses:lenses format:mode[@"format"] duration:[mode[@"duration"] CMTimeValue]]) continue;
        struct utsname u; uname(&u);
        matrix_float4x3 transform; [mode[@"extrinsics"] getBytes:&transform length:sizeof(transform)];
        geometry=@{@"model":@(u.machine),@"cameras":@[lenses[0].deviceType,lenses[1].deviceType],
                   @"virtualCamera":rig.deviceType,@"targetFPS":mode[@"fps"],@"T_1_from_0_mm":rows(transform.columns,4)};
        CMVideoDimensions dims=CMVideoFormatDescriptionGetDimensions(rig.activeFormat.formatDescription);
        if (!rawMode) {
            for (int i=0;i<2;i++) {
                encoders[i]=makeEncoder(dims.width,dims.height,mode[@"fps"]);
                if (!encoders[i]) { [self status:@"Could not start low-latency H.264 encoding"]; return; }
            }
        }
        BOOL pairOnArrival=[NSProcessInfo.processInfo.arguments containsObject:@"--pair-on-arrival"];
        if (!pairOnArrival && !rawMode && ![NSProcessInfo.processInfo.arguments containsObject:@"--no-preencode"])
            early=[[StereoPreencoder alloc] initWithSession:session original:outputs dimensions:dims fps:mode[@"fps"] queue:capture];
        if (pairOnArrival) {
            for (int i=0;i<2;i++) {
                sampleQueues[i]=[NSMutableArray new];
                [outputs[i] setSampleBufferDelegate:self queue:capture];
            }
        } else {
            sync=[[AVCaptureDataOutputSynchronizer alloc] initWithDataOutputs:outputs];
            [sync setDelegate:self queue:capture];
        }
        [self startMotion];
        [self listenUSB];
        return;
    }
    [self status:@"No supported calibrated rear camera pair"];
}
- (void)startMotion {
    motion=[CMMotionManager new];
    if (!motion.deviceMotionAvailable) return;
    motionHistory=[NSMutableArray new];
    motionQueue=[NSOperationQueue new];
    motionQueue.maxConcurrentOperationCount=1;
    motion.deviceMotionUpdateInterval=0.01;
    [motion startDeviceMotionUpdatesUsingReferenceFrame:CMAttitudeReferenceFrameXArbitraryZVertical
        toQueue:motionQueue withHandler:^(CMDeviceMotion *sample,NSError *error) {
            if (!sample || error) return;
            @synchronized (self->motionHistory) {
                [self->motionHistory addObject:sample];
                if (self->motionHistory.count>64) [self->motionHistory removeObjectAtIndex:0];
            }
        }];
}
- (void)addPitchTo:(NSMutableDictionary *)meta hostTime:(double)frame {
    meta[@"pitchDeg"]=NSNull.null;
    meta[@"gravityCamera"]=NSNull.null;
    meta[@"motionOffsetMs"]=NSNull.null;
    if (!isfinite(frame)) return;
    CMDeviceMotion *nearest=nil;
    @synchronized (motionHistory) {
        for (CMDeviceMotion *sample in motionHistory)
            if (!nearest || fabs(sample.timestamp-frame)<fabs(nearest.timestamp-frame)) nearest=sample;
    }
    if (!nearest || fabs(nearest.timestamp-frame)>0.05) return;
    CMAcceleration g=nearest.gravity;
    meta[@"pitchDeg"]=@(cameraPitchDegrees(g.x,g.y,g.z));
    // Unrotated rear image: right is device -Y, down is -X, forward is -Z.
    meta[@"gravityCamera"]=@[@(-g.y), @(-g.x), @(-g.z)];
    meta[@"motionOffsetMs"]=@((nearest.timestamp-frame)*1000);
}
- (void)listenUSB {
    int fd=socket(AF_INET,SOCK_STREAM,0), one=1;
    struct sockaddr_in addr={.sin_len=sizeof(addr),.sin_family=AF_INET,.sin_port=htons(49173),.sin_addr.s_addr=htonl(INADDR_LOOPBACK)};
    setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    if (bind(fd,(void *)&addr,sizeof(addr)) || listen(fd,2) || fcntl(fd,F_SETFL,O_NONBLOCK)<0) {
        close(fd); [self status:@"USB listener failed. Reopen Cam Teleop."]; return;
    }
    listener=dispatch_source_create(DISPATCH_SOURCE_TYPE_READ,fd,0,capture);
    dispatch_source_set_event_handler(listener,^{
        int next=accept(fd,NULL,NULL);
        if (next<0) return;
        int on=1; struct timeval timeout={1,0};
        fcntl(next,F_SETFL,0);
        setsockopt(next,SOL_SOCKET,SO_NOSIGPIPE,&on,sizeof(on));
        setsockopt(next,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        if(self->client>=0) {shutdown(self->client,SHUT_RDWR); close(self->client);}
        for (int i=0;i<2;i++) [self->sampleQueues[i] removeAllObjects];
        self->client=next; [self->early setConnected:YES]; self->sentPair=NO; self->connectionID++;
        [self status:@"Mac connected · waiting for matched frames"];
    });
    dispatch_resume(listener);
    NSNotificationCenter *nc=NSNotificationCenter.defaultCenter;
    for (NSNotificationName name in @[UIApplicationDidBecomeActiveNotification, AVCaptureSessionInterruptionEndedNotification, AVCaptureSessionRuntimeErrorNotification]) {
        [nc addObserver:self selector:@selector(resumeCapture:) name:name object:nil];
    }
    [session startRunning];
    [self status:@"Ready · run receive.py on the Mac"];
}
- (void)resumeCapture:(NSNotification *)note {
    NSError *error=note.userInfo[AVCaptureSessionErrorKey];
    if (error && error.code!=AVErrorMediaServicesWereReset) {
        dispatch_async(capture,^{
            if (self->early) [self restorePairing];
            else [self status:error.localizedDescription];
        });
        return;
    }
    dispatch_async(capture,^{ if (!self->session.isRunning && !self->session.isInterrupted) [self->session startRunning]; });
}
- (void)waitingFor:(NSString *)reason {
    CFTimeInterval now=NSProcessInfo.processInfo.systemUptime;
    if (sentPair || now-lastCaptureStatus<0.5) return;
    lastCaptureStatus=now;
    [self status:reason];
}
- (void)restorePairing {
    double now=encoderNow();
    if (repairingSync || now-lastSyncRepair<1) return;
    repairingSync=YES;
    lastSyncRepair=now;
    // Let the current delegate callback finish before rebuilding the original graph.
    dispatch_async(capture,^{
        [self->sync setDelegate:nil queue:NULL];
        [self->early detachFromSession:self->session];
        self->early=nil;
        self->sync=[[AVCaptureDataOutputSynchronizer alloc] initWithDataOutputs:self->outputs];
        [self->sync setDelegate:self queue:self->capture];
        self->repairingSync=NO;
        if (!self->session.running && !self->session.interrupted) [self->session startRunning];
    });
}
- (void)captureOutput:(AVCaptureOutput *)output didOutputSampleBuffer:(CMSampleBufferRef)sample fromConnection:(AVCaptureConnection *)connection {
    // Both streams come from the same hardware-synchronized virtual camera.
    // A strict fraction of a sensor period makes the capture cycle unambiguous.
    NSUInteger eye=[outputs indexOfObjectIdenticalTo:(AVCaptureVideoDataOutput *)output];
    if (eye>=2 || !CMTIME_IS_NUMERIC(CMSampleBufferGetPresentationTimeStamp(sample))) return;
    if (client<0) return;
    NSMutableArray *q=sampleQueues[eye];
    [q addObject:(__bridge id)sample];
    if (q.count>4) [q removeObjectAtIndex:0];
    while (sampleQueues[0].count && sampleQueues[1].count) {
        id a=sampleQueues[0][0],b=sampleQueues[1][0];
        CMTime at=CMSampleBufferGetPresentationTimeStamp((__bridge CMSampleBufferRef)a);
        CMTime bt=CMSampleBufferGetPresentationTimeStamp((__bridge CMSampleBufferRef)b);
        double delta=CMTimeGetSeconds(CMTimeSubtract(at,bt));
        if (fabs(delta)*[geometry[@"targetFPS"] doubleValue] >= .35) {
            [sampleQueues[delta<0 ? 0 : 1] removeObjectAtIndex:0];
            continue;
        }
        [sampleQueues[0] removeObjectAtIndex:0]; [sampleQueues[1] removeObjectAtIndex:0];
        [self processPair:@[a,b] callback:CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))];
    }
}
- (void)dataOutputSynchronizer:(AVCaptureDataOutputSynchronizer *)sender didOutputSynchronizedDataCollection:(AVCaptureSynchronizedDataCollection *)group {
    if (sender!=sync || repairingSync) return;
    sequence++;
    if (client<0 || pending>=(rawMode ? 1 : 2)) return;
    double callback=CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()));
    NSMutableArray *samples=[NSMutableArray new];
    for (AVCaptureVideoDataOutput *out in outputs) {
        AVCaptureSynchronizedSampleBufferData *data=(id)[group synchronizedDataForCaptureOutput:out];
        if (!data || data.sampleBufferWasDropped) { [self waitingFor:@"Waiting for both camera buffers"]; return; }
        [samples addObject:(__bridge id)data.sampleBuffer];
    }
    [self processPair:samples callback:callback];
}
- (void)processPair:(NSArray *)samples callback:(double)callback {
    if (sampleQueues[0]) sequence++;
    if (client<0 || pending>=(rawMode ? 1 : 2)) return;
    NSMutableArray *buffers=[NSMutableArray new], *views=[NSMutableArray new];
    CMTime pts=kCMTimeInvalid;
    for (id retained in samples) {
        CMSampleBufferRef sample=(__bridge CMSampleBufferRef)retained;
        CMTime t=CMSampleBufferGetPresentationTimeStamp(sample);
        if (!CMTIME_IS_NUMERIC(t)) { [self waitingFor:@"Missing camera timestamp"]; return; }
        // Hardware aligns frame centers. Each sensor retains its own presentation time.
        if (!rawMode && CMTIME_IS_VALID(pts) &&
            fabs(CMTimeGetSeconds(CMTimeSubtract(t,pts)))*[geometry[@"targetFPS"] doubleValue]>=0.5) {
            // A neighboring capture cycle cannot authorize the second eye.
            // Discard isolated mismatches without tearing down working early outputs.
            if (++mismatchedPairs>=3) [self restorePairing];
            return;
        }
        if (!CMTIME_IS_VALID(pts)) pts=t;
        CVPixelBufferRef p=CMSampleBufferGetImageBuffer(sample);
        NSData *intrinsic=(__bridge NSData *)CMGetAttachment(sample,kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,NULL);
        if (intrinsic.length!=sizeof(matrix_float3x3)) { [self waitingFor:@"Waiting for camera intrinsics"]; return; }
        if (!p || CVPixelBufferGetPlaneCount(p)!=2) { [self waitingFor:@"Waiting for NV12 camera buffers"]; return; }
        matrix_float3x3 k; [intrinsic getBytes:&k length:sizeof(k)];
        [buffers addObject:(__bridge id)p];
        [views addObject:@{@"K":rows(k.columns,3),@"width":@(CVPixelBufferGetWidth(p)),@"height":@(CVPixelBufferGetHeight(p)),@"format":@(CVPixelBufferGetPixelFormatType(p)),@"pts":@[@(t.value),@(t.timescale)],@"strides":@[@(CVPixelBufferGetBytesPerRowOfPlane(p,0)),@(CVPixelBufferGetBytesPerRowOfPlane(p,1))],@"planeRows":@[@(CVPixelBufferGetHeightOfPlane(p,0)),@(CVPixelBufferGetHeightOfPlane(p,1))]}];
    }
    mismatchedPairs=0;
    NSMutableDictionary *meta=[geometry mutableCopy];
    meta[@"pairing"]=sampleQueues[0] ? @"constituent_pts" : @"av_synchronizer";
    meta[@"views"]=views; meta[@"sequence"]=@(sequence);
    CMClockRef clock=session.synchronizationClock;
    double frameHost=clock ? CMTimeGetSeconds(CMSyncConvertTime(pts,clock,CMClockGetHostTimeClock())) : NAN;
    if (isfinite(frameHost)) meta[@"captureToPairMs"]=@((callback-frameHost)*1000);
    [self addPitchTo:meta hostTime:frameHost];
    NSMutableArray *prepared=[NSMutableArray new];
    if (early) for (int i=0;i<2;i++) {
        NSArray *stamp=views[i][@"pts"];
        CMTime t=CMTimeMake([stamp[0] longLongValue],[stamp[1] intValue]);
        EncodedEye *eye=[early takeEye:i at:t];
        [prepared addObject:eye ?: NSNull.null];
    }
    int fd=dup(client); if (fd<0) return;
    NSUInteger sendingID=connectionID;
    pending++;
    double enqueued=CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()));
    dispatch_async(network,^{
        double dequeued=CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()));
        meta[@"senderQueueMs"]=@((dequeued-enqueued)*1000);
        BOOL ok=YES;
        NSArray *encoded=nil;
        unsigned earlyMask=0;
        if (!self->rawMode) {
            EncodedEye *selected[2];
            BOOL reconnect=self->encoderConnection!=sendingID;
            for (int i=0;i<2;i++) {
                EncodedEye *eye=prepared.count && prepared[i]!=NSNull.null ? prepared[i] : nil;
                // A predicted picture may follow only its own encoder’s previous picture.
                // Switching reference chains requires an independently decodable frame.
                uint64_t previous=self->lastEarlySerial[i];
                BOOL continuous=!reconnect && previous && eye.serial==previous+1;
                BOOL matches=eye && sameNV12Image((__bridge CVPixelBufferRef)eye.source,(__bridge CVPixelBufferRef)buffers[i]);
                eye.source=nil;
                if (matches && encodedSuccessfully(eye) && (eye.keyFrame || continuous)) {
                    selected[i]=eye;
                    earlyMask |= 1u<<i;
                    self->lastEarlySerial[i]=eye.serial;
                } else {
                    NSArray *stamp=views[i][@"pts"];
                    CMTime t=CMTimeMake([stamp[0] longLongValue],[stamp[1] intValue]);
                    selected[i]=encodeEye(self->encoders[i],(__bridge CVPixelBufferRef)buffers[i],t,reconnect || previous!=0,nil);
                    self->lastEarlySerial[i]=0;
                }
            }
            ok=encodedSuccessfully(selected[0]) && encodedSuccessfully(selected[1]);
            if (ok) {
                self->encoderConnection=sendingID;
                encoded=@[selected[0].bytes,selected[1].bytes];
                meta[@"preencodedViews"]=@[@((earlyMask&1)!=0),@((earlyMask&2)!=0)];
                meta[@"codec"]=@"h264-annexb";
                meta[@"encodedBytes"]=@[@([encoded[0] length]),@([encoded[1] length])];
                meta[@"encodeMs"]=@((MAX(selected[0].finish,selected[1].finish)-
                                     MIN(selected[0].start,selected[1].start))*1000);
            }
        }
        // A one-byte Mac clock probe is acknowledged in the next outgoing header.
        // This never waits for the receiver and works with older receive-only clients.
        uint8_t probe=0;
        BOOL clockProbe=recv(fd,&probe,1,MSG_DONTWAIT)==1 && probe=='T';
        double packetHost=CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()));
        if (clockProbe) meta[@"clockReplyHostS"]=@(packetHost);
        if (isfinite(frameHost)) {
            meta[@"captureHostS"]=@(frameHost);
            meta[@"captureToPacketMs"]=@((packetHost-frameHost)*1000);
        }
        NSData *header=[NSJSONSerialization dataWithJSONObject:meta options:0 error:nil];
        uint32_t length=htonl((uint32_t)header.length);
        ok=ok && header && writeAll(fd,&length,4) && writeAll(fd,header.bytes,header.length);
        for (NSData *unit in encoded) ok=ok && writeAll(fd,unit.bytes,unit.length);
        for (id item in (self->rawMode ? buffers : nil)) {
            CVPixelBufferRef p=(__bridge CVPixelBufferRef)item;
            if (!ok || CVPixelBufferLockBaseAddress(p,kCVPixelBufferLock_ReadOnly)!=0) {ok=NO; break;}
            for (int i=0;i<2 && ok;i++) ok=writeAll(fd,CVPixelBufferGetBaseAddressOfPlane(p,i),CVPixelBufferGetBytesPerRowOfPlane(p,i)*CVPixelBufferGetHeightOfPlane(p,i));
            CVPixelBufferUnlockBaseAddress(p,kCVPixelBufferLock_ReadOnly);
        }
        if (!ok) shutdown(fd,SHUT_RDWR);
        close(fd);
        dispatch_async(self->capture,^{
            self->pending--;
            if (sendingID!=self->connectionID) return;
            if (!ok) {
                if (self->client>=0) close(self->client);
                self->client=-1;
                [self->early setConnected:NO];
                [self status:@"Ready · reconnect Mac"];
            } else {
                [self->early didUseEarlyMask:earlyMask];
                if (!self->sentPair) {
                    self->sentPair=YES;
                    [self status:@"Streaming matched stereo pairs"];
                }
            }
        });
    });
}
@end
int main(int argc,char **argv) {
    @autoreleasepool {return UIApplicationMain(argc,argv,nil,NSStringFromClass(App.class));}
}
