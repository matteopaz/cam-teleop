// One Annex B access unit per eye, with parameter sets on random-access frames.
#import <VideoToolbox/VideoToolbox.h>

static BOOL isRandomAccessSample(CMSampleBufferRef sample) {
    CFArrayRef a=CMSampleBufferGetSampleAttachmentsArray(sample,false);
    if (!a || !CFArrayGetCount(a)) return YES;
    return CFDictionaryGetValue(CFArrayGetValueAtIndex(a,0),kCMSampleAttachmentKey_NotSync)!=kCFBooleanTrue;
}

static NSData *annexB(CMSampleBufferRef sample) {
    CMFormatDescriptionRef format=CMSampleBufferGetFormatDescription(sample);
    const uint8_t start[]={0,0,0,1};
    size_t count=0;
    int prefix=0;
    if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format,0,NULL,NULL,&count,&prefix) || prefix!=4) return nil;
    NSMutableData *result=[NSMutableData data];
    if (isRandomAccessSample(sample)) {
        for (size_t i=0;i<count;i++) {
            const uint8_t *bytes=NULL; size_t size=0;
            if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format,i,&bytes,&size,NULL,NULL)) return nil;
            [result appendBytes:start length:4];
            [result appendBytes:bytes length:size];
        }
    }
    CMBlockBufferRef block=CMSampleBufferGetDataBuffer(sample);
    if (!block) return nil;
    size_t length=CMBlockBufferGetDataLength(block), offset=result.length;
    [result increaseLengthBy:length];
    uint8_t *bytes=(uint8_t *)result.mutableBytes+offset;
    if (CMBlockBufferCopyDataBytes(block,0,length,bytes)) return nil;
    for (size_t pos=0;pos<length;) {
        if (length-pos<4) return nil;
        uint32_t n; memcpy(&n,bytes+pos,4); n=ntohl(n);
        if (!n || n>length-pos-4) return nil;
        memcpy(bytes+pos,start,4); pos+=4+n;
    }
    return result;
}

static VTCompressionSessionRef makeEncoder(int width,int height,NSNumber *fps) {
    VTCompressionSessionRef encoder=NULL;
    NSDictionary *spec=@{(__bridge id)kVTVideoEncoderSpecification_EnableLowLatencyRateControl:@YES};
    if (VTCompressionSessionCreate(NULL,width,height,kCMVideoCodecType_H264,(__bridge CFDictionaryRef)spec,NULL,NULL,NULL,NULL,&encoder)) return NULL;
    NSDictionary *properties=@{(__bridge id)kVTCompressionPropertyKey_RealTime:@YES,
        (__bridge id)kVTCompressionPropertyKey_AllowFrameReordering:@NO,
        (__bridge id)kVTCompressionPropertyKey_AverageBitRate:@20000000,
        (__bridge id)kVTCompressionPropertyKey_ExpectedFrameRate:fps,
        (__bridge id)kVTCompressionPropertyKey_MaxKeyFrameInterval:fps};
    if (VTSessionSetProperties(encoder,(__bridge CFDictionaryRef)properties) || VTCompressionSessionPrepareToEncodeFrames(encoder)) {
        VTCompressionSessionInvalidate(encoder);
        CFRelease(encoder);
        return NULL;
    }
    return encoder;
}

static double encoderNow(void) { return NSProcessInfo.processInfo.systemUptime; }

@interface EncodedEye : NSObject
@property(nonatomic, strong, readonly) dispatch_group_t completion;
@property(nonatomic, strong) NSData *bytes;
@property(nonatomic) BOOL keyFrame;
@property(nonatomic) double start, finish;
// Optional early outputs retain their source until the synchronizer confirms the image.
@property(nonatomic, strong) id source;
@property(nonatomic) CMTime pts;
@property(nonatomic) uint64_t serial;
@end

@implementation EncodedEye
- (instancetype)init {
    if ((self=[super init])) _completion=dispatch_group_create();
    return self;
}
@end

static EncodedEye *encodeEye(VTCompressionSessionRef encoder,CVPixelBufferRef image,CMTime pts,BOOL forceKey,dispatch_queue_t queue) {
    EncodedEye *eye=[EncodedEye new];
    eye.pts=pts;
    id retainedImage=(__bridge id)image;
    NSDictionary *options=forceKey ? @{(__bridge id)kVTEncodeFrameOptionKey_ForceKeyFrame:@YES} : nil;
    dispatch_group_enter(eye.completion);
    dispatch_block_t submit=^{
        eye.start=encoderNow();
        OSStatus status=VTCompressionSessionEncodeFrameWithOutputHandler(encoder,(__bridge CVPixelBufferRef)retainedImage,
            pts,kCMTimeInvalid,(__bridge CFDictionaryRef)options,NULL,
            ^(OSStatus error,VTEncodeInfoFlags flags,CMSampleBufferRef sample) {
                if (!error && sample) {
                    eye.keyFrame=isRandomAccessSample(sample);
                    eye.bytes=annexB(sample);
                }
                eye.finish=encoderNow();
                dispatch_group_leave(eye.completion);
            });
        if (status) dispatch_group_leave(eye.completion);
    };
    if (queue) dispatch_async(queue,submit); else submit();
    return eye;
}

static BOOL encodedSuccessfully(EncodedEye *eye) {
    return eye && !dispatch_group_wait(eye.completion,dispatch_time(DISPATCH_TIME_NOW,2*NSEC_PER_SEC)) && eye.bytes.length;
}
