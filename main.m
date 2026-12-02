#import <UIKit/UIKit.h>
#import <AVFoundation/AVFoundation.h>
#import <simd/simd.h>
#import <CoreMotion/CoreMotion.h>
#import "Pitch.h"
#import <sys/utsname.h>
#import <netinet/in.h>
#import <unistd.h>
#import <fcntl.h>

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
@interface App : UIResponder <UIApplicationDelegate,AVCaptureDataOutputSynchronizerDelegate>
@property(strong) UIWindow *window;
@end
@implementation App {
    UILabel *label;
    AVCaptureMultiCamSession *session;
    AVCaptureDataOutputSynchronizer *sync;
    NSArray<AVCaptureVideoDataOutput *> *outputs;
    NSDictionary *geometry;
    CMMotionManager *motion;
    NSOperationQueue *motionQueue;
    NSMutableArray<CMDeviceMotion *> *motionHistory;
    dispatch_queue_t capture,network;
    dispatch_source_t listener;
    int client;
    BOOL busy, sentPair;
    NSUInteger sequence, connectionID;
}
- (void)status:(NSString *)message {
    dispatch_async(dispatch_get_main_queue(), ^{ self->label.text=message; });
}
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)opts {
    self.window=[[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];
    UIViewController *vc=[UIViewController new];
    label=[[UILabel alloc] initWithFrame:vc.view.bounds];
    label.autoresizingMask=UIViewAutoresizingFlexibleWidth|UIViewAutoresizingFlexibleHeight;
    label.textAlignment=NSTextAlignmentCenter; label.numberOfLines=0;
    vc.view.backgroundColor=UIColor.systemBackgroundColor;
    [vc.view addSubview:label]; self.window.rootViewController=vc; [self.window makeKeyAndVisible];
    app.idleTimerDisabled=YES; client=-1;
    capture=dispatch_queue_create("capture",0); network=dispatch_queue_create("send",0);
    [self status:@"Waiting for camera permission"];
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL ok){
        dispatch_async(self->capture, ^{
            if (!ok) { [self status:@"Allow camera access in Settings"]; return; }
            [self setup];
        });
    }];
    return YES;
}
- (BOOL)configure:(NSArray<AVCaptureDevice *> *)devices fps:(int)fps {
    AVCaptureMultiCamSession *s=[AVCaptureMultiCamSession new];
    NSMutableArray *os=[NSMutableArray new];
    [s beginConfiguration];
    for (AVCaptureDevice *d in devices) {
        AVCaptureDeviceFormat *best=nil; int bestWidth=0;
        for (AVCaptureDeviceFormat *f in d.formats) {
            CMVideoDimensions dim=CMVideoFormatDescriptionGetDimensions(f.formatDescription);
            OSType type=CMFormatDescriptionGetMediaSubType(f.formatDescription);
            if (!f.multiCamSupported || dim.width>1920 || dim.width<320 ||
                (type!='420f' && type!='420v')) continue;
            for (AVFrameRateRange *r in f.videoSupportedFrameRateRanges)
                if (r.minFrameRate<=fps && r.maxFrameRate>=fps &&
                    (!best || abs(dim.width-640)<abs(bestWidth-640))) {
                    best=f; bestWidth=dim.width;
                }
        }
        if (!best || ![d lockForConfiguration:nil]) return NO;
        d.activeFormat=best;
        d.activeVideoMinFrameDuration=d.activeVideoMaxFrameDuration=CMTimeMake(1,fps);
        if (d.geometricDistortionCorrectionSupported) d.geometricDistortionCorrectionEnabled=NO;
        [d unlockForConfiguration];
        AVCaptureDeviceInput *input=[AVCaptureDeviceInput deviceInputWithDevice:d error:nil];
        if (!input || ![s canAddInput:input]) return NO;
        input.videoMinFrameDurationOverride=CMTimeMake(1,fps);
        [s addInputWithNoConnections:input];
        AVCaptureVideoDataOutput *out=[AVCaptureVideoDataOutput new];
        out.alwaysDiscardsLateVideoFrames=YES;
        out.videoSettings=@{(id)kCVPixelBufferPixelFormatTypeKey:@(CMFormatDescriptionGetMediaSubType(best.formatDescription))};
        if (![s canAddOutput:out]) return NO;
        [s addOutputWithNoConnections:out];
        NSArray *ports=[input portsWithMediaType:AVMediaTypeVideo sourceDeviceType:d.deviceType sourceDevicePosition:d.position];
        if (!ports.count) return NO;
        AVCaptureConnection *c=[AVCaptureConnection connectionWithInputPorts:@[ports.firstObject] output:out];
        if (![s canAddConnection:c]) return NO;
        [s addConnection:c];
        if ([best isVideoStabilizationModeSupported:AVCaptureVideoStabilizationModeStandard]) c.preferredVideoStabilizationMode=AVCaptureVideoStabilizationModeOff;
        if (!c.cameraIntrinsicMatrixDeliverySupported) return NO;
        c.cameraIntrinsicMatrixDeliveryEnabled=YES;
        [os addObject:out];
    }
    [s commitConfiguration];
    if (s.hardwareCost>1) return NO;
    session=s; outputs=os;
    sync=[[AVCaptureDataOutputSynchronizer alloc] initWithDataOutputs:os];
    [sync setDelegate:self queue:capture];
    return YES;
}
- (void)setup {
    NSArray *types=@[AVCaptureDeviceTypeBuiltInWideAngleCamera,AVCaptureDeviceTypeBuiltInUltraWideCamera,AVCaptureDeviceTypeBuiltInTelephotoCamera];
    AVCaptureDeviceDiscoverySession *discovery=[AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:types mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionBack];
    for (NSString *secondary in [types subarrayWithRange:NSMakeRange(1,2)]) {
        for (NSSet *set in discovery.supportedMultiCamDeviceSets) {
            AVCaptureDevice *a=nil,*b=nil;
            for (AVCaptureDevice *d in set) {
                if ([d.deviceType isEqual:types[0]]) a=d;
                if ([d.deviceType isEqual:secondary]) b=d;
            }
            if (!a || !b) continue;
            NSData *e=[AVCaptureDevice extrinsicMatrixFromDevice:a toDevice:b];
            if (e.length!=sizeof(matrix_float4x3)) continue;
            for (NSNumber *rate in @[@120,@60,@30,@24]) {
                if (![self configure:@[a,b] fps:rate.intValue]) continue;
                struct utsname u; uname(&u);
                matrix_float4x3 transform; [e getBytes:&transform length:sizeof(transform)];
                geometry=@{@"model":@(u.machine),@"cameras":@[a.deviceType,b.deviceType],@"targetFPS":rate,@"T_1_from_0_mm":rows(transform.columns,4)};
                [self startMotion];
                [self listenUSB]; return;
            }
        }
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
- (void)addPitchTo:(NSMutableDictionary *)meta frameTime:(CMTime)pts {
    meta[@"pitchDeg"]=NSNull.null;
    meta[@"motionOffsetMs"]=NSNull.null;
    CMClockRef clock=session.synchronizationClock;
    if (!clock) return;
    double frame=CMTimeGetSeconds(CMSyncConvertTime(pts,clock,CMClockGetHostTimeClock()));
    if (!isfinite(frame)) return;
    CMDeviceMotion *nearest=nil;
    @synchronized (motionHistory) {
        for (CMDeviceMotion *sample in motionHistory)
            if (!nearest || fabs(sample.timestamp-frame)<fabs(nearest.timestamp-frame)) nearest=sample;
    }
    if (!nearest || fabs(nearest.timestamp-frame)>0.05) return;
    CMAcceleration g=nearest.gravity;
    meta[@"pitchDeg"]=@(cameraPitchDegrees(g.x,g.y,g.z));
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
        self->client=next; self->sentPair=NO; self->connectionID++;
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
        [self status:error.localizedDescription]; return;
    }
    dispatch_async(capture,^{ if (!self->session.isRunning && !self->session.isInterrupted) [self->session startRunning]; });
}
- (void)dataOutputSynchronizer:(AVCaptureDataOutputSynchronizer *)sender didOutputSynchronizedDataCollection:(AVCaptureSynchronizedDataCollection *)group {
    sequence++;
    if (client<0 || busy) return;
    NSMutableArray *buffers=[NSMutableArray new], *views=[NSMutableArray new];
    CMTime pts=kCMTimeInvalid;
    for (AVCaptureVideoDataOutput *out in outputs) {
        AVCaptureSynchronizedSampleBufferData *data=(id)[group synchronizedDataForCaptureOutput:out];
        if (!data || data.sampleBufferWasDropped) return;
        CMSampleBufferRef sample=data.sampleBuffer;
        CMTime t=CMSampleBufferGetPresentationTimeStamp(sample);
        if (!CMTIME_IS_NUMERIC(t) || (CMTIME_IS_VALID(pts) && CMTimeCompare(t,pts))) return;
        pts=t;
        CVPixelBufferRef p=CMSampleBufferGetImageBuffer(sample);
        NSData *intrinsic=(__bridge NSData *)CMGetAttachment(sample,kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,NULL);
        if (intrinsic.length!=sizeof(matrix_float3x3) || !p || CVPixelBufferGetPlaneCount(p)!=2) return;
        matrix_float3x3 k; [intrinsic getBytes:&k length:sizeof(k)];
        [buffers addObject:(__bridge id)p];
        [views addObject:@{@"K":rows(k.columns,3),@"width":@(CVPixelBufferGetWidth(p)),@"height":@(CVPixelBufferGetHeight(p)),@"format":@(CVPixelBufferGetPixelFormatType(p)),@"pts":@[@(t.value),@(t.timescale)],@"strides":@[@(CVPixelBufferGetBytesPerRowOfPlane(p,0)),@(CVPixelBufferGetBytesPerRowOfPlane(p,1))],@"planeRows":@[@(CVPixelBufferGetHeightOfPlane(p,0)),@(CVPixelBufferGetHeightOfPlane(p,1))]}];
    }
    NSMutableDictionary *meta=[geometry mutableCopy]; meta[@"views"]=views; meta[@"sequence"]=@(sequence);
    [self addPitchTo:meta frameTime:pts];
    NSData *header=[NSJSONSerialization dataWithJSONObject:meta options:0 error:nil];
    int fd=dup(client); if (fd<0) return;
    // Hold a duplicate while sending so reconnects cannot redirect a partial packet.
    NSUInteger sendingID=connectionID;
    busy=YES;
    dispatch_async(network,^{
        uint32_t length=htonl((uint32_t)header.length);
        BOOL ok=writeAll(fd,&length,4) && writeAll(fd,header.bytes,header.length);
        for (id item in buffers) {
            CVPixelBufferRef p=(__bridge CVPixelBufferRef)item;
            if (!ok || CVPixelBufferLockBaseAddress(p,kCVPixelBufferLock_ReadOnly)!=0) {ok=NO; break;}
            for (int i=0;i<2 && ok;i++) ok=writeAll(fd,CVPixelBufferGetBaseAddressOfPlane(p,i),CVPixelBufferGetBytesPerRowOfPlane(p,i)*CVPixelBufferGetHeightOfPlane(p,i));
            CVPixelBufferUnlockBaseAddress(p,kCVPixelBufferLock_ReadOnly);
        }
        if (!ok) shutdown(fd,SHUT_RDWR);
        close(fd);
        dispatch_async(self->capture,^{ self->busy=NO; if(sendingID!=self->connectionID) return; if (!ok) {close(self->client); self->client=-1; [self status:@"Ready · reconnect Mac"]; } else if (!self->sentPair) {self->sentPair=YES; [self status:@"Streaming matched stereo pairs"];} });
    });
}
@end
int main(int argc,char **argv) {
    @autoreleasepool {return UIApplicationMain(argc,argv,nil,NSStringFromClass(App.class));}
}
